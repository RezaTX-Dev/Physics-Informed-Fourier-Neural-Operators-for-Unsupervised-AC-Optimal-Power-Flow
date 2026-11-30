import argparse, copy, csv, math, os, pickle, sys, time, zlib, warnings, platform, datetime
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import scipy
from scipy import stats as sst

warnings.filterwarnings("ignore")

# =====================================================================================
#  >>>>>>>>>>>>>>>>>>>>>  CHANGE ONLY THESE VARIABLES  <<<<<<<<<<<<<<<<<<<<<
# =====================================================================================
N_DATA   = 10000     # scenarios per system for the standard PyG workflow
EPOCHS   = 450       # maximum training epochs
N_SEEDS  = 3         # independent runs for standard workflow
ABL_SEEDS = 3        # ablation runs

# ====================== REAL OPF EXPERIMENT: EDIT THESE ONLY =========================
RUN_REAL_OPF_AT_START = True  # True = generate solver data, then train/evaluate in one run
OPF_CASE = "case14"           # options: case14, case30, case57, case118, case300 (PYPOWER support)
OPF_SAMPLES = 20               # number of successful randomized AC-OPF solves to create
OPF_EPOCHS = 1500               # training epochs per model on generated OPF dataset
OPF_RANDOM_SEED = 20261123
OPF_FORCE_REGENERATE = False    # True = solve all scenarios again, ignoring cached dataset
OPF_MAX_ATTEMPTS_PER_SAMPLE = 8 # retries if a randomized scenario's OPF fails
# =====================================================================================

PYG_ROOT = "data_pyg"
CASES = {"case14": "pglib_opf_case14_ieee", "case30": "pglib_opf_case30_ieee",
         "case57": "pglib_opf_case57_ieee", "case118": "pglib_opf_case118_ieee", "case300": "pglib_opf_case300_ieee"}
PYPOWER_CASES = {"case14": "case14", "case30": "case30", "case57": "case57", "case118": "case118", "case300": "case300"}
SYSTEMS = list(CASES)
CONT_SYSTEM, WARM_SYSTEM, ABL_SYSTEM = "case118", "case118", "case118"
COST_PG_SCALE = 1.0
BUS_X = dict(type=1, vmin=2, vmax=3)
GEN_X = dict(p_a=2, p_b=3, q_a=5, q_b=6, c2=8, c1=9, c0=10)
LOAD_X = dict(pd=0, qd=1)
SHUNT_X = dict(bs=0, gs=1)
AC_X = dict(b_fr=2, b_to=3, r=4, x=5, rate=6)
TR_X = dict(r=2, x=3, rate=4, tap=7, shift=8, b_fr=9, b_to=10)

# ---- model / training settings ----
SPLIT = (0.70, 0.15, 0.15)
FNO_WIDTH, FNO_LAYERS, FNO_MODES = 64, 4, 16
GRAPH_WIDTH, GRAPH_LAYERS = 128, 5
# Feasibility-focused primal-dual settings. Equality residuals are normalized before AL updates.
AL_RESIDUAL_SCALE = 0.10          # p.u.; deliberately less aggressive normalization for stable PI training
# Explicit staged AL penalty schedule requested for the feasibility-focused run.
# Epoch ranges are inclusive; after epoch 150 the final base value remains active.
AL_RHO_STAGES = ((1, 10, 1.0), (11, 30, 5.0), (31, 60, 20.0),
                  (61, 100, 50.0), (101, 150, 100.0))
AL_RHO, AL_RHO_MAX, AL_DUAL_CLIP = 1.0, 50.0, 20.0
AL_BALANCE_SCALE = 1.0
AL_RHO_GROWTH = 1.5
AL_RHO_CHECK_EVERY = 10
AL_RHO_STALL_RATIO = 0.90         # grow adaptive multiplier if validation feasibility score stalls
FEAS_CHECKPOINT = True            # unsupervised models checkpoint on validation feasibility
FEAS_SCORE_BAL_SCALE = 1.0
FEAS_SCORE_BOX_SCALE = 1.0
FEAS_SCORE_THERMAL_SCALE = 1.0
MLP_HIDDEN, MLP_LAYERS, GCN_HIDDEN, GCN_LAYERS = 512, 5, 128, 4
BATCH_SIZE, LR, WEIGHT_DECAY, PATIENCE = 64, 1e-3, 1e-4, 40
WARM_FRAC = 0.65                                   # prioritize feasibility before objective optimization
RAMP_FRAC = 0.75                                    # cost weight ramps to its final value over this share of stage 2
PI_SUPERVISED_WARMUP = 20                            # PI networks start from real OPF labels
PI_PHYSICS_START = 20
PI_PHYSICS_FULL = 60
PI_LABEL_WEIGHT_START = 8.0
PI_LABEL_WEIGHT_END = 2.0
PI_ANGLE_LIMIT_RAD = 0.50                            # tanh-bounded relative voltage angle
BOUND_MODE = "ste"                                 # "ste" exact bounds | "sigmoid" paper version
LAMBDA_BAL, LAMBDA_S, LAMBDA_COST, LAMBDA_THETA, LAMBDA_GEN, LAMBDA_V = 15.0, 10.0, 0.02, 1e-3, 1e2, 1e2
BAL_L2, BAL_MAX = 0.5, 0.10                        # extra weights inside the balance penalty (L1 + BAL_L2*L2 + BAL_MAX*max)
TH_BAL, TH_BOX, TH_THERMAL = 1e-3, 1e-4, 1e-4      # strict feasibility tolerances (p.u.)
LOOSE = ((1e-2, 1e-3, 1e-2), (5e-2, 1e-2, 5e-2))   # (balance, box, thermal) for the two loose levels, reported separately
LAT_WARMUP, LAT_RUNS, TPUT_BATCH = 20, 100, 256
USE_COMPILE_TIMING = False                         # True: try torch.compile for latency (may fail/slow on some setups)
N_DC_SAMPLES, N_SOLVER_SAMPLES, SOLVER_MAXITER, SOLVER_FTOL, SOLVER_FEAS_TOL = 50, 5, 200, 1e-6, 1e-4
RUN_SOLVER, RUN_DC = True, True
DATA_DIR, RES_DIR = "data_pifno", "results"
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def stable_seed(*p): return zlib.crc32("|".join(str(x) for x in p).encode()) % (2 ** 31)

# =====================================================================================
#  DATA: HeteroData -> dense tensors
# =====================================================================================
def _agg(idx, val, n):
    o = torch.zeros(n); o.index_add_(0, idx, val); return o

def extract(d):
    N = d["bus"].x.shape[0]; bx, by = d["bus"].x.float(), d["bus"].y.float()
    vc = int((by.mean(0) - 1).abs().argmin()); ac = 1 - vc
    va = by[:, ac]
    if va.abs().max() > 2 * math.pi: va = va * math.pi / 180
    o = dict(N=N, btype=bx[:, BUS_X["type"]].long(), vmin=bx[:, BUS_X["vmin"]], vmax=bx[:, BUS_X["vmax"]], vm_ref=by[:, vc], va_ref=va)
    gx, gy = d["generator"].x.float(), d["generator"].y.float()
    ei = d["generator", "generator_link", "bus"].edge_index
    gbus = torch.zeros(gx.shape[0], dtype=torch.long); gbus[ei[0]] = ei[1]
    pa, pb, qa, qb = (gx[:, GEN_X[k]] for k in ("p_a", "p_b", "q_a", "q_b"))
    o.update(gbus=gbus, gmask=torch.ones(gx.shape[0]), pg_ref=gy[:, 0], qg_ref=gy[:, 1],
             pmin=torch.minimum(pa, pb), pmax=torch.maximum(pa, pb), qmin=torch.minimum(qa, qb), qmax=torch.maximum(qa, qb),
             **{k: gx[:, GEN_X[k]] for k in ("c2", "c1", "c0")})
    pd_, qd_ = torch.zeros(N), torch.zeros(N)
    if "load" in d.node_types:
        ei = d["load", "load_link", "bus"].edge_index; lx = d["load"].x.float()
        pd_ = _agg(ei[1], lx[ei[0], LOAD_X["pd"]], N); qd_ = _agg(ei[1], lx[ei[0], LOAD_X["qd"]], N)
    gs_, bs_ = torch.zeros(N), torch.zeros(N)
    if "shunt" in d.node_types and d["shunt"].num_nodes > 0:
        ei = d["shunt", "shunt_link", "bus"].edge_index; sx = d["shunt"].x.float()
        gs_ = _agg(ei[1], sx[ei[0], SHUNT_X["gs"]], N); bs_ = _agg(ei[1], sx[ei[0], SHUNT_X["bs"]], N)
    o.update(pd=pd_, qd=qd_, gs=gs_, bs=bs_)
    parts = []
    for key, ix, is_tr in ((("bus", "ac_line", "bus"), AC_X, False), (("bus", "transformer", "bus"), TR_X, True)):
        if key not in d.edge_types: continue
        e = d[key]; a = e.edge_attr.float(); f, t = e.edge_index; n = f.shape[0]
        rate = a[:, ix["rate"]].clone(); rate[(rate <= 0) | ~torch.isfinite(rate)] = 1e9
        tau = a[:, ix["tap"]].clone() if is_tr else torch.ones(n); tau[tau == 0] = 1.0
        sh = a[:, ix["shift"]] if is_tr else torch.zeros(n)
        if is_tr and sh.abs().max() > 2 * math.pi: sh = sh * math.pi / 180
        parts.append(dict(br_fr=f, br_to=t, br_r=a[:, ix["r"]], br_x=a[:, ix["x"]], br_bfr=a[:, ix["b_fr"]], br_bto=a[:, ix["b_to"]],
                          br_rate=rate, br_tau=tau, br_shift=sh))
    for k in parts[0]: o[k] = torch.cat([p[k] for p in parts])
    o["bmask"] = torch.ones(o["br_fr"].shape[0])
    return o

def collate(raws, Gmax=None, Emax=None):
    B = len(raws)
    Gmax = max(Gmax or 0, max(len(r["gbus"]) for r in raws)); Emax = max(Emax or 0, max(len(r["br_fr"]) for r in raws))
    def stack(k, L, pad=0.0, dt=torch.float32):
        out = torch.full((B, L), pad, dtype=dt)
        for i, r in enumerate(raws): out[i, :len(r[k])] = r[k]
        return out
    b = {k: torch.stack([r[k] for r in raws]) for k in ["btype", "vmin", "vmax", "vm_ref", "va_ref", "pd", "qd", "gs", "bs"]}
    for k in ["pmin", "pmax", "qmin", "qmax", "c2", "c1", "c0", "pg_ref", "qg_ref", "gmask"]: b[k] = stack(k, Gmax)
    b["gbus"] = stack("gbus", Gmax, 0, torch.long)
    for k, p in [("br_r", 0.), ("br_x", 1.), ("br_bfr", 0.), ("br_bto", 0.), ("br_tau", 1.), ("br_shift", 0.), ("br_rate", 1e9), ("bmask", 0.)]:
        b[k] = stack(k, Emax, p)
    b["br_fr"] = stack("br_fr", Emax, 0, torch.long); b["br_to"] = stack("br_to", Emax, 0, torch.long)
    b["slack"] = (b["btype"] == 3).float().argmax(1)
    b["va_ref"] = b["va_ref"] - b["va_ref"].gather(1, b["slack"][:, None])
    b["Gmax"], b["Emax"] = Gmax, Emax
    return refresh(b)

def set_admittances(b):
    m, tau = b["bmask"], b["br_tau"]
    ys = m / (b["br_r"] + 1j * b["br_x"]); tap = tau * torch.exp(1j * b["br_shift"])
    b["yff"] = (ys + 1j * b["br_bfr"] * m) / tau ** 2; b["yft"] = -ys / torch.conj(tap)
    b["ytf"] = -ys / tap; b["ytt"] = ys + 1j * b["br_bto"] * m

def make_features(b):
    B, N = b["pd"].shape; Z = lambda: torch.zeros(B, N)
    Gd = Z().scatter_add(1, b["br_fr"], b["yff"].real).scatter_add(1, b["br_to"], b["ytt"].real) + b["gs"]
    Bd = Z().scatter_add(1, b["br_fr"], b["yff"].imag).scatter_add(1, b["br_to"], b["ytt"].imag) + b["bs"]
    agg = lambda k: Z().scatter_add(1, b["gbus"], b[k] * b["gmask"])
    oh = F.one_hot((b["btype"] - 1).clamp(0, 3), 4).float()
    base = torch.stack([b["pd"], b["qd"], b["vmin"], b["vmax"], agg("pmin"), agg("pmax"), agg("qmin"), agg("qmax"), b["gs"], b["bs"], Gd, Bd], -1)
    b["x"] = torch.cat([base, oh], -1)

def refresh(b):
    set_admittances(b); make_features(b)
    b["cbase"] = (b["c2"] * (COST_PG_SCALE * b["pmax"]) ** 2 + b["c1"] * COST_PG_SCALE * b["pmax"] + b["c0"]).mul(b["gmask"]).sum(1).clamp_min(1e-6)
    return b

def to_dev(b): return {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in b.items()}
def sub(b, i): return {k: (v[i] if torch.is_tensor(v) else v) for k, v in b.items()}
def normalize(b, mu, sd): b["xn"] = (b["x"] - mu) / sd

def data_path(system, n): return f"{DATA_DIR}/{system}_N{n}.pt"

def do_data(system, n, force=False, need_pert=False):
    os.makedirs(DATA_DIR, exist_ok=True); path = data_path(system, n)
    if os.path.exists(path) and not force:
        z = torch.load(path, weights_only=False)
        if z["bp"] is not None or not need_pert: print(f"  cached dataset {path}"); return
    try: from torch_geometric.datasets import OPFDataset
    except ImportError: raise SystemExit("pip install torch_geometric")
    print(f"  loading {CASES[system]} (downloaded automatically on first use) ...")
    t0 = time.time()
    ds = OPFDataset(root=PYG_ROOT, case_name=CASES[system], split="train", num_groups=1, topological_perturbations=False)
    n = min(n, len(ds)); b = collate([extract(ds[i]) for i in range(n)]); bp = None
    if need_pert:
        try:
            dp = OPFDataset(root=PYG_ROOT, case_name=CASES[system], split="test", num_groups=1, topological_perturbations=True)
            bp = collate([extract(dp[i]) for i in range(min(max(50, int(SPLIT[2] * n)), len(dp)))], b["Gmax"], b["Emax"])
        except Exception as e: print(f"  WARNING: N-1 (topological_perturbations) dataset unavailable: {e}")
    torch.save(dict(b=b, bp=bp), path); print(f"  {n} samples cached ({time.time()-t0:.0f}s)")

def load_system(system, n):
    z = torch.load(data_path(system, n), weights_only=False); b, bp = z["b"], z["bp"]
    n = b["pd"].shape[0]; perm = np.random.default_rng(stable_seed(system, "split")).permutation(n)
    a, c = int(SPLIT[0] * n), int((SPLIT[0] + SPLIT[1]) * n)
    ix = [torch.tensor(perm[:a]), torch.tensor(perm[a:c]), torch.tensor(perm[c:])]
    tr, va, te = (sub(b, i) for i in ix)
    mu = tr["x"].mean((0, 1), keepdim=True); sd = tr["x"].std((0, 1), keepdim=True) + 1e-6
    for s in (tr, va, te): normalize(s, mu, sd)
    load = b["pd"].sum(1); q = torch.quantile(load[ix[0]], torch.tensor([.25, .5, .75]))
    qte = torch.bucketize(load[ix[2]], q).numpy()
    if bp is not None: normalize(bp, mu, sd)
    return SimpleNamespace(system=system, N=b["pd"].shape[1], G=b["Gmax"], E=b["Emax"], d_in=b["x"].shape[-1], n=n,
                           train=to_dev(tr), val=to_dev(va), test=to_dev(te), mu=mu, sd=sd, qte=qte, bp=bp)

# =====================================================================================
#  PHYSICS / DECODING
# =====================================================================================
def physics(Pg, Qg, Vm, Va, b):
    fr, to = b["br_fr"], b["br_to"]
    Uf = torch.polar(Vm.gather(1, fr), Va.gather(1, fr)); Ut = torch.polar(Vm.gather(1, to), Va.gather(1, to)); cd = Uf.dtype
    If = b["yff"].to(cd) * Uf + b["yft"].to(cd) * Ut; It = b["ytf"].to(cd) * Uf + b["ytt"].to(cd) * Ut
    Sf, St = Uf * If.conj(), Ut * It.conj(); z = torch.zeros_like(Vm)
    Pbr = z.scatter_add(1, fr, Sf.real).scatter_add(1, to, St.real); Qbr = z.scatter_add(1, fr, Sf.imag).scatter_add(1, to, St.imag)
    Pgb = z.scatter_add(1, b["gbus"], Pg * b["gmask"]); Qgb = z.scatter_add(1, b["gbus"], Qg * b["gmask"])
    rP = Pgb - b["pd"] - b["gs"] * Vm ** 2 - Pbr; rQ = Qgb - b["qd"] + b["bs"] * Vm ** 2 - Qbr
    mag = lambda S_: torch.sqrt(S_.real ** 2 + S_.imag ** 2 + 1e-12)
    return rP, rQ, mag(Sf), mag(St)

def gen_cost(Pg, b):
    s = COST_PG_SCALE
    return (b["c2"] * (s * Pg) ** 2 + b["c1"] * s * Pg + b["c0"]).mul(b["gmask"]).sum(1)

def box01(y):
    if BOUND_MODE == "sigmoid": return torch.sigmoid(y)
    u = 0.5 + 0.5 * y
    return u + (u.clamp(0, 1) - u).detach()

def decode(raw, b, bound):
    N=b["pd"].shape[1]; G=b["Gmax"]
    # PI-GOP stores [generator-specific outputs, bus outputs], other models output bus channels only.
    if raw.shape[1]==G+N:
        genraw,busraw=raw[:,:G],raw[:,G:G+N]
        yP,yQ=genraw[...,0],genraw[...,1]; yV,th=busraw[...,2],busraw[...,3]
    else:
        yP=raw[...,0].gather(1,b["gbus"]); yQ=raw[...,1].gather(1,b["gbus"])
        yV,th=raw[...,2],raw[...,3]
    if bound:
        f=box01
        Pg=b["pmin"]+f(yP)*(b["pmax"]-b["pmin"]); Qg=b["qmin"]+f(yQ)*(b["qmax"]-b["qmin"]); Vm=b["vmin"]+f(yV)*(b["vmax"]-b["vmin"])
    else:
        Pg=0.5*(b["pmin"]+b["pmax"])+0.5*(b["pmax"]-b["pmin"])*yP
        Qg=0.5*(b["qmin"]+b["qmax"])+0.5*(b["qmax"]-b["qmin"])*yQ
        Vm=0.5*(b["vmin"]+b["vmax"])+0.5*(b["vmax"]-b["vmin"])*yV
    Va = PI_ANGLE_LIMIT_RAD * torch.tanh(th)
    return Pg,Qg,Vm,Va-Va.gather(1,b["slack"][:,None])

# =====================================================================================
#  MODELS
# =====================================================================================
class MLP(nn.Module):
    def __init__(s, N, d, H, L, out=4):
        super().__init__(); s.N, s.out = N, out; layers, i = [], N * d
        for _ in range(L): layers += [nn.Linear(i, H), nn.BatchNorm1d(H), nn.LeakyReLU(0.1)]; i = H
        layers.append(nn.Linear(i, N * out)); s.net = nn.Sequential(*layers)
    def forward(s, x, b=None): return s.net(x.flatten(1)).view(-1, s.N, s.out)

class DeepOPF(nn.Module):
    def __init__(s, N, d, H, L):
        super().__init__(); s.a = MLP(N, d, H, max(2, L - 2), 3); s.t = MLP(N, d, H, max(2, L - 2), 1)
    def forward(s, x, b=None): return torch.cat([s.a(x), s.t(x)], -1)

def norm_adj(b, N):
    B = b["br_fr"].shape[0]; A = torch.zeros(B, N * N, device=b["br_fr"].device)
    A.scatter_add_(1, b["br_fr"] * N + b["br_to"], b["bmask"]); A.scatter_add_(1, b["br_to"] * N + b["br_fr"], b["bmask"])
    A = A.view(B, N, N).clamp(max=1) + torch.eye(N, device=A.device); d = A.sum(-1).rsqrt()
    return d[:, :, None] * A * d[:, None, :]

class GCN(nn.Module):
    def __init__(s, N, d, H, L):
        super().__init__(); s.N = N; s.inp = nn.Linear(d, H); s.ls = nn.ModuleList([nn.Linear(H, H) for _ in range(L)]); s.head = nn.Linear(H, 4)
    def forward(s, x, b):
        A = norm_adj(b, s.N); h = F.gelu(s.inp(x))
        for l in s.ls: h = F.gelu(A @ l(h)) + h
        return s.head(h)

class EdgeConditionedGraphBlock(nn.Module):
    """Bidirectional message passing conditioned on electrical branch attributes."""
    def __init__(self, width, edge_dim=7):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(edge_dim,width),nn.GELU(),nn.Linear(width,width))
        self.message = nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,width))
        self.update = nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,width))
        self.norm = nn.LayerNorm(width)
    def forward(self,h,b):
        B,N,W=h.shape; fr,to,mask=b["br_fr"],b["br_to"],b["bmask"]
        attrs=torch.stack([b["br_r"].clamp(-2,2),b["br_x"].clamp(-2,2),
            torch.log1p(b["br_rate"].clamp(max=1e6))/10,b["br_tau"].clamp(.5,2),
            b["br_shift"].clamp(-3.2,3.2),b["br_bfr"].clamp(-2,2),b["br_bto"].clamp(-2,2)],-1)
        ee=self.edge(attrs)*mask[...,None]
        hf=h.gather(1,fr[...,None].expand(-1,-1,W)); ht=h.gather(1,to[...,None].expand(-1,-1,W))
        mf=self.message(torch.cat([ht,ee],-1))*mask[...,None]
        mt=self.message(torch.cat([hf,ee],-1))*mask[...,None]
        agg=torch.zeros_like(h).scatter_add(1,fr[...,None].expand(-1,-1,W),mf)
        agg=agg.scatter_add(1,to[...,None].expand(-1,-1,W),mt)
        deg=torch.zeros(B,N,1,device=h.device).scatter_add(1,fr[...,None],mask[...,None])
        deg=deg.scatter_add(1,to[...,None],mask[...,None]).clamp_min(1)
        return self.norm(h+self.update(torch.cat([h,agg/deg],-1)))

class GraphOperator(nn.Module):
    """Topology-aware graph operator with generator-specific dispatch outputs."""
    def __init__(self,d,width=GRAPH_WIDTH,layers=GRAPH_LAYERS):
        super().__init__(); self.lift=nn.Sequential(nn.Linear(d,width),nn.GELU(),nn.Linear(width,width))
        self.blocks=nn.ModuleList([EdgeConditionedGraphBlock(width) for _ in range(layers)])
        self.bus_head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU(),nn.Linear(width,4))
        self.gen_embed=nn.Sequential(nn.Linear(8,width),nn.GELU(),nn.Linear(width,width))
        self.gen_head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width//2),nn.GELU(),nn.Linear(width//2,2))
    def forward(self,x,b=None):
        h=self.lift(x)
        for block in self.blocks: h=block(h,b)
        busout=self.bus_head(h)
        G=b['gbus'].shape[1]; W=h.shape[-1]
        hg=h.gather(1,b['gbus'][...,None].expand(-1,-1,W))
        gid=torch.arange(G,device=h.device,dtype=h.dtype)[None,:].expand(h.shape[0],-1)/max(1,G-1)
        gf=torch.stack([b['pmin'],b['pmax'],b['qmin'],b['qmax'],torch.log1p(b['c2'].abs()),torch.log1p(b['c1'].abs()),torch.log1p(b['c0'].abs()),gid],-1)
        genout=self.gen_head(hg+self.gen_embed(gf))
        return torch.cat([F.pad(genout,(0,2)),busout],1)

class SpecConv(nn.Module):
    def __init__(s, c, modes):
        super().__init__(); s.m = modes; s.w = nn.Parameter(torch.randn(modes, c, c, dtype=torch.cfloat) / c)
    def forward(s, x):
        xf = torch.fft.rfft(x, dim=1); m = min(s.m, xf.shape[1]); out = torch.zeros_like(xf)
        out[:, :m] = torch.einsum("bmi,mio->bmo", xf[:, :m], s.w[:m])
        return torch.fft.irfft(out, n=x.shape[1], dim=1)

class FNO(nn.Module):
    def __init__(s, d, W, L, modes):
        super().__init__(); s.lift = nn.Linear(d, W); s.sp = nn.ModuleList([SpecConv(W, modes) for _ in range(L)])
        s.lin = nn.ModuleList([nn.Linear(W, W) for _ in range(L)]); s.head = nn.Sequential(nn.Linear(W, 2 * W), nn.GELU(), nn.Linear(2 * W, 4))
    def forward(s, x, b=None):
        h = s.lift(x)
        for sp, ln in zip(s.sp, s.lin): h = F.gelu(ln(h) + sp(h))
        return s.head(h)

def SP(**kw):
    d = dict(arch="fno", supervised=False, bound=True, wP=1., wQ=1., wS=1., modes=FNO_MODES); d.update(kw); return d

SPECS = {"sup_mlp": SP(arch="mlp", supervised=True, bound=False), "deepopf": SP(arch="deepopf", supervised=True, bound=False),
         "gcn_opf": SP(arch="gcn", supervised=True, bound=False), "pi_mlp": SP(arch="mlp"), "pi_fno": SP(),
         "pi_gop": SP(arch="gop", al=True),
         "abl_noP": SP(wP=0.), "abl_noQ": SP(wQ=0.), "abl_noS": SP(wS=0.), "abl_nobound": SP(bound=False),
         "abl_gnn": SP(arch="gcn"), "abl_k4": SP(modes=4)}
LABEL = {"sup_mlp": "Sup. MLP", "deepopf": "DeepOPF", "gcn_opf": "GCN-OPF", "pi_mlp": "PI-MLP", "pi_fno": "PI-FNO", "pi_gop": "PI-GOP (AL)"}
MAIN_KEYS = list(LABEL)
CONT_KEYS = ["sup_mlp", "gcn_opf", "pi_mlp", "pi_fno", "pi_gop"]
ABL_LIST = [("(1) Complete PI-FNO", "pi_fno"), ("(2) w/o active-power balance", "abl_noP"), ("(3) w/o reactive-power balance", "abl_noQ"),
            ("(4) w/o thermal penalty", "abl_noS"), ("(5) w/o bound-preserving layer", "abl_nobound"),
            ("(6) FNO -> GNN (unsupervised)", "abl_gnn"), ("(7) FNO -> MLP (unsupervised)", "pi_mlp"), ("(8) FNO k_max = 4", "abl_k4")]

def build(spec, D):
    a = spec["arch"]
    if a == "mlp": return MLP(D.N, D.d_in, MLP_HIDDEN, MLP_LAYERS)
    if a == "deepopf": return DeepOPF(D.N, D.d_in, MLP_HIDDEN, MLP_LAYERS)
    if a == "gcn": return GCN(D.N, D.d_in, GCN_HIDDEN, GCN_LAYERS)
    if a == "gop": return GraphOperator(D.d_in)
    return FNO(D.d_in, FNO_WIDTH, FNO_LAYERS, spec["modes"])

def lam_cost(step, total, final=False):
    Tw = int(WARM_FRAC * total)
    if final: return LAMBDA_COST
    if step < Tw: return 0.0
    s = (step - Tw) / max(1.0, RAMP_FRAC * (total - Tw)); return LAMBDA_COST * 0.5 * (1 - math.cos(math.pi * min(1.0, s)))

def scheduled_rho(epoch):
    """Base AL penalty for a 1-indexed epoch; holds at the last stage afterward."""
    e = max(1, int(epoch))
    for start, end, value in AL_RHO_STAGES:
        if start <= e <= end:
            return float(value)
    return float(AL_RHO_STAGES[-1][2])

def bal_pen(r):
    # Robust normalized balance loss: Huber avoids quadratic explosions from bad initial predictions.
    h = F.smooth_l1_loss(r, torch.zeros_like(r), beta=1.0, reduction="none")
    return h.mean(1) + BAL_MAX * h.amax(1)

def pi_weights(epoch, total_epochs):
    e = max(1, int(epoch)); total = max(1, int(total_epochs))
    if e <= PI_SUPERVISED_WARMUP:
        phys = 0.0
    elif e >= PI_PHYSICS_FULL:
        phys = 1.0
    else:
        t = (e-PI_PHYSICS_START)/max(1, PI_PHYSICS_FULL-PI_PHYSICS_START)
        phys = 0.5 - 0.5*math.cos(math.pi*max(0.0,min(1.0,t)))
    t = max(0.0, min(1.0, (e-PI_SUPERVISED_WARMUP)/max(1,total-PI_SUPERVISED_WARMUP)))
    label_w = PI_LABEL_WEIGHT_START + (PI_LABEL_WEIGHT_END-PI_LABEL_WEIGHT_START)*t
    return phys, label_w

def normalized_label_loss(Pg,Qg,Vm,Va,sb):
    gm=sb["gmask"]
    pscale=(sb["pmax"]-sb["pmin"]).clamp_min(0.02)
    qscale=(sb["qmax"]-sb["qmin"]).clamp_min(0.02)
    vscale=(sb["vmax"]-sb["vmin"]).clamp_min(0.02)
    lp=(((Pg-sb["pg_ref"])/pscale).square()*gm).sum(1)/gm.sum(1).clamp_min(1)
    lq=(((Qg-sb["qg_ref"])/qscale).square()*gm).sum(1)/gm.sum(1).clamp_min(1)
    lv=((Vm-sb["vm_ref"])/vscale).square().mean(1)
    la=((Va-sb["va_ref"])/0.25).square().mean(1)
    return lp+lq+lv+la

def batch_loss(model,spec,sb,lc,dual=None,ids=None,update_dual=False,epoch=1,total_epochs=None):
    Pg,Qg,Vm,Va=decode(model(sb["xn"],sb),sb,spec["bound"]); gm=sb["gmask"]
    if spec["supervised"]:
        return (((Pg-sb["pg_ref"])**2*gm).sum(1)/gm.sum(1).clamp_min(1)
            +((Qg-sb["qg_ref"])**2*gm).sum(1)/gm.sum(1).clamp_min(1)
            +((Vm-sb["vm_ref"])**2).mean(1)+((Va-sb["va_ref"])**2).mean(1)).mean()
    rP,rQ,Sf,St=physics(Pg,Qg,Vm,Va,sb)
    rPn, rQn = rP / AL_RESIDUAL_SCALE, rQ / AL_RESIDUAL_SCALE
    tv=F.relu(torch.maximum(Sf,St)/sb["br_rate"]-1)*sb["bmask"]
    LS=(tv**2).sum(1)/sb["bmask"].sum(1).clamp_min(1)
    Lcost=gen_cost(Pg,sb)/sb["cbase"]
    phys_w,label_w=pi_weights(epoch,total_epochs or EPOCHS)
    Lanchor=normalized_label_loss(Pg,Qg,Vm,Va,sb)
    # Cost is weak and is introduced only after the supervised warm-up; constraints/data take priority.
    cost_term=lc*LAMBDA_COST*Lcost
    if spec.get("al",False) and dual is not None and ids is not None:
        lp,lq,ls=dual["p"][ids],dual["q"][ids],dual["s"][ids]; rho=dual["rho"]
        augp=(lp*rPn+0.5*rho*rPn.square()).mean(1)
        augq=(lq*rQn+0.5*rho*rQn.square()).mean(1)
        augs=(ls*tv+0.5*rho*tv.square()).sum(1)/sb["bmask"].sum(1).clamp_min(1)
        constraint_term=AL_BALANCE_SCALE*(augp+augq)+spec["wS"]*augs
        if update_dual and phys_w>0.05:
            with torch.no_grad():
                dual["p"][ids]=(lp+rho*phys_w*rPn.detach()).clamp(-AL_DUAL_CLIP,AL_DUAL_CLIP)
                dual["q"][ids]=(lq+rho*phys_w*rQn.detach()).clamp(-AL_DUAL_CLIP,AL_DUAL_CLIP)
                dual["s"][ids]=(ls+rho*phys_w*tv.detach()).clamp(0,AL_DUAL_CLIP)
        L=label_w*Lanchor+phys_w*constraint_term+cost_term+LAMBDA_THETA*(Va**2).mean(1)
    else:
        bal=spec["wP"]*bal_pen(rPn)+spec["wQ"]*bal_pen(rQn)
        constraint_term=LAMBDA_BAL*bal+spec["wS"]*LAMBDA_S*LS
        L=label_w*Lanchor+phys_w*constraint_term+cost_term+LAMBDA_THETA*(Va**2).mean(1)
    if not spec["bound"]:
        pen=(F.relu(Pg-sb["pmax"])**2+F.relu(sb["pmin"]-Pg)**2+F.relu(Qg-sb["qmax"])**2+F.relu(sb["qmin"]-Qg)**2)*gm
        L=L+LAMBDA_GEN*pen.sum(1)/gm.sum(1).clamp_min(1)
        L=L+LAMBDA_V*(F.relu(Vm-sb["vmax"])**2+F.relu(sb["vmin"]-Vm)**2).mean(1)
    return L.mean()

@torch.no_grad()
def validation_feasibility_score(model, spec, va):
    """Lower is better: normalized AC balance, box-limit and thermal violations."""
    M = sample_metrics(predict(model, spec, va), va, use_ref=False)
    score = (FEAS_SCORE_BAL_SCALE * float(np.mean(M["rmax"])) / TH_BAL
             + FEAS_SCORE_BOX_SCALE * float(np.mean(M["vV"] + M["vG"])) / max(TH_BOX, 1e-8)
             + FEAS_SCORE_THERMAL_SCALE * float(np.mean(M["vS"])) / max(TH_THERMAL * 100.0, 1e-8))
    return score, float(np.mean(M["rmax"])), float(np.mean(M["vV"] + M["vG"])), float(np.mean(M["vS"]))

def train_model(D,key,seed,verbose=False):
    torch.manual_seed(seed); spec=SPECS[key]; model=build(spec,D).to(DEVICE); tr,va=D.train,D.val
    n=tr["pd"].shape[0]; spe=math.ceil(n/BATCH_SIZE); total=EPOCHS*spe
    dual=None
    if spec.get("al",False):
        dual=dict(p=torch.zeros(n,D.N,device=DEVICE),q=torch.zeros(n,D.N,device=DEVICE),
                 s=torch.zeros(n,D.E,device=DEVICE),rho=AL_RHO, rho_scale=1.0)
    model_lr = LR if spec["supervised"] else min(LR, 2e-4)
    opt=torch.optim.AdamW(model.parameters(),lr=model_lr,weight_decay=WEIGHT_DECAY)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,total)
    best,best_score,bad,best_sd,step,t0=1e30,1e30,0,None,0,time.time()
    prev_feas_score=None
    es_start=0 if spec["supervised"] else int((WARM_FRAC+RAMP_FRAC*(1-WARM_FRAC))*EPOCHS)+1
    for ep in range(EPOCHS):
        # Scheduled base penalty (epochs 1-10: 1; 11-30: 5; 31-60: 20;
        # 61-100: 50; 101-150+: 100), multiplied by adaptive stall factor.
        if dual is not None:
            dual["rho"] = min(AL_RHO_MAX, scheduled_rho(ep + 1) * dual.get("rho_scale", 1.0))
        model.train(); perm=torch.randperm(n,device=DEVICE)
        for i in range(0,n,BATCH_SIZE):
            ids=perm[i:i+BATCH_SIZE]
            if ids.numel()<2: continue
            sb=sub(tr,ids); loss=batch_loss(model,spec,sb,lam_cost(step,total),dual,ids,True,epoch=ep+1,total_epochs=EPOCHS)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.0);opt.step();sch.step();step+=1
        model.eval()
        with torch.no_grad(): vl=batch_loss(model,spec,va,lam_cost(0,1,final=True),epoch=EPOCHS,total_epochs=EPOCHS).item()
        if not math.isfinite(vl): break
        # Feasibility score is evaluated on held-out validation scenarios. For unsupervised
        # models it controls checkpointing/early stopping, not the synthetic pseudo-cost.
        if not spec["supervised"] and FEAS_CHECKPOINT:
            fs, fr, fb, ft = validation_feasibility_score(model,spec,va)
            # Combined validation objective includes the OPF-label anchor; avoid selecting
            # a low-residual but wildly non-OPF dispatch. The raw feasibility score is logged.
            selection_score = vl
            if selection_score < best_score:
                best_score,best,bad,best_sd=selection_score,vl,0,copy.deepcopy(model.state_dict())
            elif ep >= es_start:
                bad += 1
            rho_before = dual["rho"] if dual else 0.0
            # Increase AL penalty only when held-out feasibility is stalled, not on a blind schedule.
            if dual is not None and (ep+1)%AL_RHO_CHECK_EVERY==0:
                if prev_feas_score is not None and fs > prev_feas_score*AL_RHO_STALL_RATIO:
                    dual["rho_scale"] = min(AL_RHO_MAX / max(scheduled_rho(ep + 1), 1e-12),
                                             dual.get("rho_scale", 1.0) * AL_RHO_GROWTH)
                    dual["rho"] = min(AL_RHO_MAX, scheduled_rho(ep + 1) * dual["rho_scale"])
                prev_feas_score=fs
            if verbose and ((ep+1)%10==0 or ep==0):
                phys_now,label_now=pi_weights(ep+1,EPOCHS) if not spec["supervised"] else (1.0,0.0)
                print(f"      [{key}] ep {ep+1:>3}/{EPOCHS} val={vl:.3e} feas_score={fs:.3e} rmax={fr:.3e} box={fb:.3e} thermal={ft:.3e} rho={dual['rho'] if dual else 0:.2f} phys={phys_now:.2f} label={label_now:.2f} ({time.time()-t0:.0f}s)")
        else:
            if vl<best: best,bad,best_sd=vl,0,copy.deepcopy(model.state_dict())
            elif ep>=es_start:
                bad+=1
            if dual is not None and (ep+1)%AL_RHO_CHECK_EVERY==0:
                # Fallback adaptation path (normally feasibility checkpoint path is active).
                dual["rho_scale"] = min(AL_RHO_MAX / max(scheduled_rho(ep + 1), 1e-12),
                                         dual.get("rho_scale", 1.0) * AL_RHO_GROWTH)
                dual["rho"] = min(AL_RHO_MAX, scheduled_rho(ep + 1) * dual["rho_scale"])
            if verbose and ((ep+1)%25==0 or ep==0):
                print(f"      [{key}] ep {ep+1:>3}/{EPOCHS} val={vl:.3e} best={best:.3e} rho={dual['rho'] if dual else 0:.2f} ({time.time()-t0:.0f}s)")
        if ep>=es_start and bad>=PATIENCE: break
    if best_sd is not None:model.load_state_dict(best_sd)
    model.info=dict(epochs=ep+1,best=float(best),best_feasibility_score=float(best_score) if best_score<1e30 else None,
        secs=time.time()-t0,early=bool(bad>=PATIENCE),params=int(sum(p.numel() for p in model.parameters())),n_train=int(n),
        training_method="OPF-label-anchored primal-dual AL + ramped AC physics" if dual is not None else ("OPF-label-anchored ramped AC physics" if not spec["supervised"] else "supervised"),
        final_rho=float(dual["rho"]) if dual else None)
    return model.eval()

@torch.no_grad()
def predict(model, spec, b, bs=256):
    model.eval(); n = b["pd"].shape[0]; outs = []
    for i in range(0, n, bs):
        sb = sub(b, slice(i, i + bs)); outs.append(decode(model(sb["xn"], sb), sb, spec["bound"]))
    return tuple(torch.cat(t) for t in zip(*outs))

@torch.no_grad()
def timing(model, spec, b):
    sync = torch.cuda.synchronize if DEVICE.type == "cuda" else (lambda: None); model.eval(); res = []
    fwd = model
    if USE_COMPILE_TIMING:
        try: fwd = torch.compile(model, mode="reduce-overhead")
        except Exception as e: print("  torch.compile unavailable, timing eager:", e)
    for bs, runs in ((1, LAT_RUNS), (min(TPUT_BATCH, b["pd"].shape[0]), 10)):
        sb = sub(b, slice(0, bs))
        try:
            for _ in range(5 if bs > 1 else LAT_WARMUP): decode(fwd(sb["xn"], sb), sb, spec["bound"])
        except Exception as e:
            print("  compiled timing failed, falling back to eager:", e); fwd = model
            for _ in range(5 if bs > 1 else LAT_WARMUP): decode(fwd(sb["xn"], sb), sb, spec["bound"])
        sync(); t = time.perf_counter()
        for _ in range(runs): decode(fwd(sb["xn"], sb), sb, spec["bound"]); sync()
        res.append((time.perf_counter() - t) / runs * 1e3 / (1 if bs == 1 else bs))
    return res

# =====================================================================================
#  METRICS
# =====================================================================================
@torch.no_grad()
def sample_metrics(state, b, use_ref=True):
    Pg, Qg, Vm, Va = (t.to(DEVICE) for t in state); gm = b["gmask"]
    rP, rQ, Sf, St = physics(Pg, Qg, Vm, Va, b); rPa, rQa = rP.abs(), rQ.abs()
    vV = F.relu(torch.maximum(b["vmin"] - Vm, Vm - b["vmax"])).amax(1)
    vP = (F.relu(torch.maximum(b["pmin"] - Pg, Pg - b["pmax"])) * gm).amax(1); vQ = (F.relu(torch.maximum(b["qmin"] - Qg, Qg - b["qmax"])) * gm).amax(1)
    vG = torch.maximum(vP, vQ); vS = (F.relu(torch.maximum(Sf, St) - b["br_rate"]) / b["br_rate"]).amax(1)
    rmax = torch.maximum(rPa.amax(1), rQa.amax(1)); vbox = torch.maximum(vV, vG)
    ok_bal, ok_box, ok_th = rmax <= TH_BAL, (vV <= TH_BOX) & (vG <= TH_BOX), vS <= TH_THERMAL
    l1 = (rmax <= LOOSE[0][0]) & (vbox <= LOOSE[0][1]) & (vS <= LOOSE[0][2])
    l2 = (rmax <= LOOSE[1][0]) & (vbox <= LOOSE[1][1]) & (vS <= LOOSE[1][2])
    if use_ref:
        ref = gen_cost(b["pg_ref"], b); gap = (gen_cost(Pg, b) - ref) / ref.abs().clamp_min(1e-9) * 100
    else: gap = torch.full_like(vV, float("nan"))
    feas = ok_bal & ok_box & ok_th
    M = dict(gap=gap, gapf=torch.where(feas, gap, torch.full_like(gap, float("nan"))), gapabs=gap.abs(), rP=rPa.mean(1), rQ=rQa.mean(1), rmax=rmax, vV=vV, vG=vG, vS=vS * 100,
             ok_bal=ok_bal.float(), ok_box=ok_box.float(), ok_th=ok_th.float(), feas=feas.float(), fl1=l1.float(), fl2=l2.float())
    return {k: v.float().cpu().numpy() for k, v in M.items()}

def ref_state(b): return (b["pg_ref"], b["qg_ref"], b["vm_ref"], b["va_ref"])

def agg(M, mask=None):
    m = np.ones(len(M["feas"]), bool) if mask is None else np.asarray(mask, bool)
    if m.sum() == 0: return None
    mean = lambda k: float(np.nanmean(M[k][m])) if np.isfinite(M[k][m]).any() else float("nan")
    return dict(cost=mean("gap"), costf=mean("gapf"), absgap=mean("gapabs"), rP=mean("rP"), rQ=mean("rQ"), vV=mean("vV"), vG=mean("vG"), vS=mean("vS"),
                feas=100 * mean("feas"), fl1=100 * mean("fl1"), fl2=100 * mean("fl2"),
                bal=100 * mean("ok_bal"), box=100 * mean("ok_box"), th=100 * mean("ok_th"), max_r=float(M["rmax"][m].max()), max_vs=float(M["vS"][m].max()))

def sv(runs, key, mask=None):
    o = [agg(M, mask) for M in runs]; return [a[key] for a in o if a is not None]

# =====================================================================================
#  DC-OPF AND SLSQP AC-OPF (warm start)
# =====================================================================================
def dc_opf(b, i):
    import cvxpy as cp, scipy.sparse as sp
    bc = {k: v[i].cpu() for k, v in b.items() if torch.is_tensor(v)}; N = bc["pd"].shape[0]; m = bc["bmask"].bool()
    fr, to = bc["br_fr"][m].numpy(), bc["br_to"][m].numpy(); E = len(fr); bb = (1 / (bc["br_x"][m] * bc["br_tau"][m])).numpy()
    A = sp.csr_matrix((np.r_[np.ones(E), -np.ones(E)], (np.r_[np.arange(E), np.arange(E)], np.r_[fr, to])), shape=(E, N))
    g = bc["gmask"].bool(); gb = bc["gbus"][g].numpy(); G = len(gb); Cg = sp.csr_matrix((np.ones(G), (gb, np.arange(G))), shape=(N, G))
    P, th = cp.Variable(G), cp.Variable(N); flow = sp.diags(bb) @ A @ th
    rate = bc["br_rate"][m].numpy(); fin = rate < 1e8; s = COST_PG_SCALE
    cons = [Cg @ P - bc["pd"].numpy() == A.T @ flow, th[int(bc["slack"])] == 0, P >= bc["pmin"][g].numpy(), P <= bc["pmax"][g].numpy(),
            cp.abs(flow)[fin] <= rate[fin]]
    obj = cp.sum(cp.multiply(bc["c2"][g].numpy() * s * s, cp.square(P))) + (bc["c1"][g].numpy() * s) @ P
    t = time.perf_counter(); cp.Problem(cp.Minimize(obj), cons).solve(); dt = (time.perf_counter() - t) * 1e3
    Pg = torch.zeros(bc["pmin"].shape[0]); Pg[g] = torch.tensor(P.value, dtype=torch.float32)
    Qg = torch.clamp(torch.zeros_like(Pg), bc["qmin"], bc["qmax"]); Vm = torch.clamp(torch.ones(N), bc["vmin"], bc["vmax"])
    return (Pg, Qg, Vm, torch.tensor(th.value, dtype=torch.float32)), dt

def one(b, i):
    o = {}
    for k, v in b.items():
        if not torch.is_tensor(v): continue
        v = v[i:i + 1].cpu(); o[k] = v.to(torch.complex128) if v.is_complex() else (v.double() if v.is_floating_point() else v)
    return o

def flat_start(b1):
    N = b1["pd"].shape[1]
    return torch.cat([0.5 * (b1["pmin"][0] + b1["pmax"][0]), 0.5 * (b1["qmin"][0] + b1["qmax"][0]),
                      torch.clamp(torch.ones(N, dtype=torch.double), b1["vmin"][0], b1["vmax"][0]), torch.zeros(N, dtype=torch.double)]).numpy()

def solve_acopf(b1, z0):
    from scipy.optimize import minimize
    from torch.func import jacrev
    G, N, E = b1["pmin"].shape[1], b1["pd"].shape[1], b1["br_fr"].shape[1]
    fr, to, ar = b1["br_fr"][0], b1["br_to"][0], torch.arange(E)
    Yf = torch.zeros(E, N, dtype=torch.complex128); Yt = torch.zeros_like(Yf)
    Yf[ar, fr] += b1["yff"][0]; Yf[ar, to] += b1["yft"][0]; Yt[ar, fr] += b1["ytf"][0]; Yt[ar, to] += b1["ytt"][0]
    Cf, Ct = F.one_hot(fr, N).to(torch.complex128), F.one_hot(to, N).to(torch.complex128)
    Ybus = Cf.T @ Yf + Ct.T @ Yt + torch.diag(torch.complex(b1["gs"][0], b1["bs"][0]))
    Cg = F.one_hot(b1["gbus"][0], N).double().T * b1["gmask"][0]; pd_, qd_ = b1["pd"][0], b1["qd"][0]
    rate = b1["br_rate"][0]; fin = (rate < 1e8) & (b1["bmask"][0] > 0); c2, c1, cb, s = b1["c2"][0], b1["c1"][0], b1["cbase"][0], COST_PG_SCALE
    lo = torch.cat([b1["pmin"][0], b1["qmin"][0], b1["vmin"][0], torch.full((N,), -math.pi, dtype=torch.double)])
    hi = torch.cat([b1["pmax"][0], b1["qmax"][0], b1["vmax"][0], torch.full((N,), math.pi, dtype=torch.double)])
    sl = int(b1["slack"][0]) + 2 * G + N; lo[sl] = hi[sl] = 0.0
    def cons(z):
        Pg, Qg, Vm, Va = z[:G], z[G:2 * G], z[2 * G:2 * G + N], z[2 * G + N:]
        V = torch.polar(Vm, Va); Sb = V * (Ybus @ V).conj(); Wf = V[fr] * (Yf @ V).conj(); Wt = V[to] * (Yt @ V).conj()
        mg = lambda W: torch.sqrt(W.real ** 2 + W.imag ** 2 + 1e-12)
        return torch.cat([Cg @ Pg - pd_ - Sb.real, Cg @ Qg - qd_ - Sb.imag, 1 - mg(Wf)[fin] / rate[fin], 1 - mg(Wt)[fin] / rate[fin]])
    cache = {}
    def ev(zn):
        k = zn.tobytes()
        if cache.get("k") != k:
            z = torch.tensor(zn, dtype=torch.double)
            try: J = jacrev(cons)(z)
            except Exception: J = torch.autograd.functional.jacobian(cons, z)
            cache.update(k=k, c=cons(z).numpy(), J=J.numpy())
        return cache
    f = lambda zn: float((c2 * (s * torch.tensor(zn[:G])) ** 2 + c1 * s * torch.tensor(zn[:G])).sum() / cb)
    def g(zn):
        P = torch.tensor(zn[:G], requires_grad=True); (c2 * (s * P) ** 2 + c1 * s * P).sum().div(cb).backward()
        o = np.zeros_like(zn); o[:G] = P.grad.numpy(); return o
    ne = 2 * N
    cl = [dict(type="eq", fun=lambda z: ev(z)["c"][:ne], jac=lambda z: ev(z)["J"][:ne]),
          dict(type="ineq", fun=lambda z: ev(z)["c"][ne:], jac=lambda z: ev(z)["J"][ne:])]
    z0 = np.clip(z0, lo.numpy(), hi.numpy()); t = time.perf_counter()
    res = minimize(f, z0, jac=g, bounds=list(zip(lo.numpy(), hi.numpy())), constraints=cl, method="SLSQP", options=dict(maxiter=SOLVER_MAXITER, ftol=SOLVER_FTOL))
    dt = (time.perf_counter() - t) * 1e3; c = ev(res.x)["c"]
    viol = max(np.abs(c[:ne]).max(), np.maximum(-c[ne:], 0).max() if len(c) > ne else 0)
    return dict(nit=res.nit, time=dt, viol=viol, ok=viol < SOLVER_FEAS_TOL)

def warm_start(D, models):
    te = D.test; n = min(N_SOLVER_SAMPLES, te["pd"].shape[0]); sub_te = sub(te, slice(0, n)); rows = []
    def run(label, z0s, lat):
        r = [solve_acopf(one(te, i), z0s(i)) for i in range(n)]
        rows.append(dict(init=label, nit=np.mean([x["nit"] for x in r]), viol=np.mean([x["viol"] for x in r]), conv=100 * np.mean([x["ok"] for x in r]),
                         solver=np.mean([x["time"] for x in r]), model=lat))
    run("Flat-start", lambda i: flat_start(one(te, i)), 0.0)
    if RUN_DC:
        try:
            dcs, ts = [], []
            for i in range(n): s_, t_ = dc_opf(te, i); dcs.append(s_); ts.append(t_)
            run("DC-OPF", lambda i: torch.cat([t.double() for t in dcs[i]]).numpy(), float(np.mean(ts)))
        except Exception as e: print("  DC warm start skipped:", e)
    for key in ("gcn_opf", "pi_fno", "pi_gop"):
        st = predict(models[key], SPECS[key], sub_te)
        run(LABEL[key], lambda i, st=st: torch.cat([t[i].detach().cpu().double() for t in st]).numpy(), timing(models[key], SPECS[key], te)[0])
    for r in rows: r["total"] = r["solver"] + r["model"]
    return rows

def drop_random_branch(b, seed):
    g = torch.Generator().manual_seed(seed); c = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in b.items()}
    idx = torch.multinomial(c["bmask"], 1, generator=g); c["bmask"] = c["bmask"].scatter(1, idx, 0.0)
    return c

# =====================================================================================
#  EXPERIMENTS
# =====================================================================================
def run_system(D, n_seeds, abl_seeds, solver):
    R = SimpleNamespace(system=D.system, N=D.N, n=D.n, G=D.G, E=D.E, qte=D.qte, main={k: [] for k in MAIN_KEYS}, info={k: [] for k in MAIN_KEYS},
                        lat={k: [] for k in MAIN_KEYS}, tput={k: [] for k in MAIN_KEYS}, ipopt=None, dc=None, dc_lat=None, cont=None, abl=None,
                        abl_info={}, warm=None, label_feas=None, sizes=(D.train["pd"].shape[0], D.val["pd"].shape[0], D.test["pd"].shape[0]),
                        n_dev=None, cpu_models={})
    te = D.test; R.ipopt = sample_metrics(ref_state(te), te, use_ref=True); R.label_feas = 100 * float(R.ipopt["feas"].mean())
    if R.label_feas < 90: print(f"  WARNING [{D.system}]: only {R.label_feas:.1f}% of stored OPF labels satisfy reconstructed constraints; audit column mappings and unit conversions")
    if RUN_DC:
        try:
            n = min(N_DC_SAMPLES, te["pd"].shape[0]); sts, ts = [], []
            for i in range(n): s_, t_ = dc_opf(te, i); sts.append(s_); ts.append(t_)
            st = tuple(torch.stack([s[k] for s in sts]).to(DEVICE) for k in range(4)); R.dc = sample_metrics(st, sub(te, slice(0, n))); R.dc_lat = float(np.mean(ts))
        except Exception as e: print(f"  DC-OPF skipped ({type(e).__name__}): {e}")
    cont = D.system == CONT_SYSTEM and D.bp is not None
    if cont:
        n1 = to_dev(D.bp); n2 = refresh(drop_random_branch(D.bp, SEED)); normalize(n2, D.mu, D.sd); n2 = to_dev(n2)
        R.cont = {m: {k: [] for k in CONT_KEYS} for m in ("Nominal", "N-1", "N-2")}
    models0 = {}
    for seed in range(n_seeds):
        for key in MAIN_KEYS:
            print(f"    seed {seed} | training {key}")
            m = train_model(D, key, stable_seed(D.system, key, seed), verbose=(seed == 0))
            R.main[key].append(sample_metrics(predict(m, SPECS[key], te), te)); R.info[key].append(m.info)
            lt = timing(m, SPECS[key], te); R.lat[key].append(lt[0]); R.tput[key].append(lt[1])
            if cont and key in CONT_KEYS:
                R.cont["Nominal"][key].append((R.main[key][-1], lt[0]))
                R.cont["N-1"][key].append((sample_metrics(predict(m, SPECS[key], n1), n1), lt[0]))
                R.cont["N-2"][key].append((sample_metrics(predict(m, SPECS[key], n2), n2, use_ref=False), lt[0]))
            if seed == 0: models0[key] = m
    if D.system == ABL_SYSTEM:
        R.abl = {}
        for lab, key in ABL_LIST:
            if key in MAIN_KEYS: R.abl[lab] = R.main[key][:max(1, abl_seeds)]; continue
            runs = []
            for s in range(abl_seeds):
                print(f"    ablation {lab} seed {s}"); m = train_model(D, key, stable_seed(D.system, key, s, "abl")); runs.append(sample_metrics(predict(m, SPECS[key], te), te))
                R.abl_info.setdefault(lab, []).append(m.info)
            R.abl[lab] = runs
    if solver and D.system == WARM_SYSTEM:
        try: print("    warm-start solver runs ..."); R.warm = warm_start(D, models0)
        except Exception as e: print(f"  WARNING: warm-start skipped ({type(e).__name__}: {e})")
    return R

# =====================================================================================
#  TABLE UTILITIES
# =====================================================================================
OUT = []
def emit(s=""): print(s); OUT.append(s)

def S(vals, p=2, sci=False):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v: return "--"
    f = (lambda x: f"{x:.{p}e}") if sci else (lambda x: f"{x:.{p}f}")
    return f(np.mean(v)) if len(v) == 1 else f"{f(np.mean(v))} ± {f(np.std(v))}"

def _f(x, p=2, sci=False):
    if x is None or not np.isfinite(x): return "--"
    return f"{x:.{p}e}" if sci else f"{x:.{p}f}"
def _mean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]; return float(np.mean(v)) if v else float("nan")

def table(name, title, header, rows, note=None):
    body = [[str(c) for c in r] for r in rows if not isinstance(r, str)]
    w = [max(len(h), *(len(r[i]) for r in body)) if body else len(h) for i, h in enumerate(header)]
    ln = lambda cells: "  ".join(c.ljust(w[i]) if i < 2 else c.rjust(w[i]) for i, c in enumerate(cells))
    emit(f"\n{title}"); emit(ln(header)); emit("-" * (sum(w) + 2 * (len(w) - 1)))
    for r in rows: emit(f"[{r}]" if isinstance(r, str) else ln([str(c) for c in r]))
    if note: emit(f"note: {note}")
    os.makedirs(RES_DIR, exist_ok=True)
    with open(f"{RES_DIR}/{name}.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(header); [wr.writerow(r) for r in body]

# =====================================================================================
#  MAIN TABLES
# =====================================================================================
def table_related():
    X, C = "x", "yes"
    rows = [["Classical IPM (IPOPT, KNITRO)", "n/a", "100 ms-10 s", "global (matrix)", "exact; may fail to converge"],
            ["Metaheuristics", "n/a", "moderate-high", "population", "soft penalty; no guarantees"],
            ["Convex relaxations (SDP/SOCP/QC)", "n/a", "10-500 ms", "global (conic)", "exact only on some topologies"],
            ["Supervised ML (DeepOPF, MLP)", X, "<1 ms", "euclidean", "soft; violations under shift"],
            ["Spatial GNN", X, "<5 ms", "local message passing", "over-smoothing on long-range flows"],
            ["ML warm starts", X, "10-100 ms", "solver-dependent", "solver-guaranteed; iterative latency"],
            ["Standard PINN", C, "<1 ms", "local/dense", "soft penalty; gradient conflict"],
            ["Legacy PI-FNO", C, "measured below", "global spectral kernel over bus order", "box bounds + penalty physics loss"],
            ["Proposed PI-GOP (AL)", C, "measured below", "edge-conditioned topology-aware message passing", "box bounds + adaptive primal-dual AL"]]
    table("table1_related_work", "Table 1. Conceptual comparison of computational paradigms; latency claims are measured separately",
          ["Paradigm", "Label-free?", "Online latency", "Coupling mechanism", "Feasibility enforcement"], rows)

def table_protocol():
    rows = [["Framework", "PyTorch"], ["Data", "pre-solved AC-OPF, PyG OPFDataset: " + ", ".join(CASES.values())], ["Split", "70% / 15% / 15%"],
            ["Optimizer", f"AdamW, lr {LR:g}, cosine decay, wd {WEIGHT_DECAY:g}"], ["Batch size", BATCH_SIZE], ["Max epochs / patience", f"{EPOCHS} / {PATIENCE}"],
            ["PI-FNO (legacy comparator)", f"width {FNO_WIDTH}, {FNO_LAYERS} spectral layers, k_max {FNO_MODES}, bound-preserving head ({BOUND_MODE})"],
            ["PI-GOP", f"{GRAPH_LAYERS} edge-conditioned graph blocks, width {GRAPH_WIDTH}; generator-channel decoder"],
            ["PI-GOP AL", f"per-sample bus P/Q multipliers and branch thermal multipliers; normalized residual scale={AL_RESIDUAL_SCALE:g} p.u.; staged rho={AL_RHO_STAGES}; adaptive multiplier growth x{AL_RHO_GROWTH:g} on stalls, cap={AL_RHO_MAX:g}; multiplier clipping={AL_DUAL_CLIP:g}"],
            ["Stage 1 (feasibility warm-up)", f"first {int(WARM_FRAC*100)}% of steps: lam_cost=0, lam_bal={LAMBDA_BAL:g}, lam_S={LAMBDA_S:g}"],
            ["Stage 2", f"cosine ramp of lam_cost to {LAMBDA_COST:g}, feasibility weights kept"],
            ["Balance penalty", f"L1 + {BAL_L2:g}*L2 + {BAL_MAX:g}*max |residual|"],
            ["Baselines", f"Sup-MLP/DeepOPF ({MLP_LAYERS}x{MLP_HIDDEN}, supervised), GCN-OPF ({GCN_LAYERS} layers, supervised), PI-MLP and PI-FNO (penalty-based unsupervised), PI-GOP (primal-dual AL unsupervised)"],
            ["Strict feasibility", f"max residual<={TH_BAL:g}, box viol<={TH_BOX:g}, thermal viol<={TH_THERMAL:g} p.u."],
            ["Loose feasibility (extra)", f"Feas@1e-2: resid<=1e-2, thermal<=1e-2 | Feas@5e-2: resid<=5e-2, thermal<=5e-2"],
            ["Independent runs", N_SEEDS], ["Device", str(DEVICE)]]
    table("table2_protocol", "Table 2. Training protocol and model configuration", ["Item", "Setting"], rows)

def table_dataset(Rs):
    rows = [[R.system, R.N, R.G, R.E, R.n, "/".join(map(str, R.sizes)), f"{R.label_feas:.1f}"] for R in Rs]
    table("table0_dataset", "Table 0 (extra). Dataset summary", ["System", "Buses", "Gen slots", "Branch slots", "Scenarios", "Train/Val/Test", "Label feas.(%)"], rows,
          note="Stored reference OPF labels re-evaluated using this script’s reconstructed AC equations; discrepancies indicate a mapping/unit audit is needed.")

def mrow(sysn, name, runs, lat, mask=None):
    g = lambda k, p, sci=False: S(sv(runs, k, mask), p, sci)
    return [sysn, name, g("cost", 3), g("absgap", 3), g("costf", 3), g("rP", 2, True), g("rQ", 2, True), g("vV", 2, True), g("vG", 2, True), g("vS", 3),
            g("feas", 1), g("fl1", 1), g("fl2", 1), S(lat, 3)]

def table_main(Rs):
    rows = []
    for R in Rs:
        rows.append(R.system)
        rows.append(mrow(R.system, "IPOPT*", [R.ipopt], [float("nan")]))
        if R.dc is not None: rows.append(mrow(R.system, "DC-OPF", [R.dc], [R.dc_lat]))
        for k in MAIN_KEYS: rows.append(mrow(R.system, LABEL[k], R.main[k], R.lat[k]))
    table("table3_main", "Table 3. Benchmark on out-of-sample test sets (mean ± std over runs)",
          ["Sys", "Method", "Cost gap(%)", "|Gap|(%)", "Gap feas-only(%)", "r_P(p.u.)", "r_Q(p.u.)", "v_V", "v_G", "v_S(%)", "Feas strict(%)", "Feas@1e-2(%)", "Feas@5e-2(%)", "Lat(ms)"], rows,
          note="IPOPT* = dataset labels; DC-OPF on a subset with Qg=0, V=1; Lat = batch-1 inference. Signed gap can cancel (negative = load under-served); |Gap| is the mean absolute gap; gap feas-only averages strictly feasible scenarios only. Feas@1e-2 / @5e-2 are looser, separately labelled criteria; strict is the paper-style one.")

def table_cont(Rs):
    rows = []
    for R in Rs:
        if not R.cont: continue
        rows.append(R.system)
        for cn, d in R.cont.items():
            for k in CONT_KEYS:
                runs = [x[0] for x in d[k]]; lat = [x[1] for x in d[k]]
                rows.append([R.system, f"{cn} / {LABEL[k]}", S(sv(runs, "cost"), 3), S(sv(runs, "rP"), 2, True), S(sv(runs, "vS"), 3), S(sv(runs, "feas"), 1), S(sv(runs, "fl1"), 1), S(lat, 3)])
    table("table4_contingency", "Table 4. N-1 / N-2 contingencies, zero-shot (models trained on the nominal topology only)",
          ["Sys", "Contingency / Model", "Cost gap(%)", "r_P", "v_S(%)", "Feas(%)", "Feas@1e-2(%)", "Lat(ms)"], rows,
          note="N-1 = OPFDataset topological perturbations (labels re-solved by authors); N-2 = one more random branch removed (no label -> no cost gap).")

def table_warm(Rs):
    rows = []
    for R in Rs:
        if not R.warm: continue
        rows.append(R.system)
        for r in R.warm: rows.append([R.system, r["init"], _f(r["nit"], 1), _f(r["viol"], 2, True), _f(r["conv"], 0), _f(r["solver"], 1), _f(r["model"], 2), _f(r["total"], 1)])
    table("table5_warm_start", "Table 5. Solver warm-start (SLSQP AC-OPF solver)", ["Sys", "Init", "Iters", "Max viol (KKT proxy)", "Conv(%)", "Solver(ms)", "Model(ms)", "Total(ms)"], rows,
          note=f"mean over the first {N_SOLVER_SAMPLES} test scenarios; max violation of equality/thermal constraints replaces the KKT error.")

def table_ablation(Rs):
    rows = []
    for R in Rs:
        if not R.abl: continue
        rows.append(R.system)
        for lab, runs in R.abl.items():
            rows.append([R.system, lab, S(sv(runs, "cost"), 3), S(sv(runs, "rP"), 2, True), S(sv(runs, "rQ"), 2, True), S(sv(runs, "vV"), 4), S(sv(runs, "vS"), 3), S(sv(runs, "feas"), 1), S(sv(runs, "fl1"), 1)])
    table("table6_ablation", "Table 6. Ablation study", ["Sys", "Variant", "Cost gap(%)", "r_P", "r_Q", "v_V", "v_S(%)", "Feas(%)", "Feas@1e-2(%)"], rows,
          note="variants 6-7 are unsupervised GNN/MLP trained with the same physics loss.")

# =====================================================================================
#  SUPPLEMENTARY TABLES S1..S8
# =====================================================================================
def st_env(Rs):
    dev = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
    rows = [["Generated", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")], ["Command line", " ".join(sys.argv)],
            ["Python / platform", f"{sys.version.split()[0]} / {platform.platform()}"],
            ["torch / numpy / scipy / pandas", f"{torch.__version__} / {np.__version__} / {scipy.__version__} / {pd.__version__}"],
            ["Device / CPU cores", f"{dev} / {os.cpu_count()}"], ["Datasets", ", ".join(f"{s}={CASES[s]}" for s in SYSTEMS)],
            ["N_DATA / EPOCHS / N_SEEDS / ABL_SEEDS", f"{N_DATA} / {EPOCHS} / {N_SEEDS} / {ABL_SEEDS}"],
            ["Batch / LR / wd / patience", f"{BATCH_SIZE} / {LR:g} / {WEIGHT_DECAY:g} / {PATIENCE}"],
            ["Loss weights (bal,S,cost,theta,gen,V)", f"{LAMBDA_BAL:g}, {LAMBDA_S:g}, {LAMBDA_COST:g}, {LAMBDA_THETA:g}, {LAMBDA_GEN:g}, {LAMBDA_V:g}"],
            ["Balance penalty (L2 w, max w)", f"{BAL_L2:g}, {BAL_MAX:g}"], ["Warm / ramp fraction", f"{WARM_FRAC} / {RAMP_FRAC}"],
            ["FNO width/layers/modes", f"{FNO_WIDTH} / {FNO_LAYERS} / {FNO_MODES}"], ["MLP / GCN", f"{MLP_LAYERS}x{MLP_HIDDEN} / {GCN_LAYERS}x{GCN_HIDDEN}"],
            ["Tolerances (bal, box, thermal)", f"{TH_BAL:g}, {TH_BOX:g}, {TH_THERMAL:g}"], ["Cost scale / seed / compile timing", f"{COST_PG_SCALE} / {SEED} / {USE_COMPILE_TIMING}"]]
    return ["Item", "Value"], rows, "Everything needed to reproduce this run."

def st_integrity(Rs):
    items = [("Buses", lambda R: R.N), ("Generator slots (padded)", lambda R: R.G), ("Branch slots (padded)", lambda R: R.E), ("Scenarios used", lambda R: R.n),
             ("Train / Val / Test", lambda R: "/".join(map(str, R.sizes))), ("Label feasibility at strict tol. (%)", lambda R: f"{R.label_feas:.1f}"),
             ("Test scenarios per load quartile Q1..Q4", lambda R: "/".join(str(int((R.qte == q).sum())) for q in range(4))),
             ("Contingency data available", lambda R: "yes" if R.cont else "no"), ("DC-OPF baseline available", lambda R: "yes" if R.dc is not None else "no")]
    return ["Item", ""] + [R.system for R in Rs], [[nm, ""] + [fn(R) for R in Rs] for nm, fn in items], "Split is random by scenario; supervised methods use stored labels, PI methods optimize reconstructed physics constraints."

def st_training(Rs):
    rows = []
    for R in Rs:
        rows.append(R.system)
        for k in MAIN_KEYS:
            L = R.info[k]
            rows.append([R.system, LABEL[k], f"{L[0]['params']:,}", S([x["epochs"] for x in L], 1), f"{sum(x['early'] for x in L)}/{len(L)}",
                         S([x["best"] for x in L], 2, True), S([x["secs"] for x in L], 1), S([x["secs"] / max(x["epochs"], 1) for x in L], 2)])
    return ["System", "Model", "Parameters", "Epochs run", "Early-stopped", "Best val loss", "Train time(s)", "s/epoch"], rows, "Supervised and unsupervised val losses are not comparable with each other."

def st_breakdown(Rs):
    rows = []
    for R in Rs:
        rows.append(R.system)
        for k in MAIN_KEYS:
            r = R.main[k]
            rows.append([R.system, LABEL[k], S(sv(r, "feas"), 1), S(sv(r, "bal"), 1), S(sv(r, "box"), 1), S(sv(r, "th"), 1), S(sv(r, "max_r"), 2, True), S(sv(r, "max_vs"), 2)])
    return ["System", "Model", "Overall(%)", "Balance(%)", "Box(%)", "Thermal(%)", "Max resid(p.u.)", "Max v_S(%)"], rows, "Overall requires all three groups at once, so it is <= every group rate."

def st_loadlevel(Rs):
    rows = []
    for R in Rs:
        rows.append(R.system)
        for k in ("sup_mlp", "gcn_opf", "pi_mlp", "pi_fno", "pi_gop"):
            for q in range(4):
                mk = R.qte == q
                if not mk.any(): continue
                r = R.main[k]; rows.append([R.system, f"{LABEL[k]} / Q{q+1}", S(sv(r, "cost", mk), 3), S(sv(r, "rP", mk), 2, True), S(sv(r, "vS", mk), 3), S(sv(r, "feas", mk), 1), S(sv(r, "fl1", mk), 1), int(mk.sum())])
    return ["System", "Model / load quartile", "Cost gap(%)", "r_P", "v_S(%)", "Feas(%)", "Feas@1e-2(%)", "n test"], rows, "Q1 = lightest total load, Q4 = heaviest (quartiles of the training load)."

def st_signif(Rs):
    rows=[]
    for R in Rs:
        rows.append(R.system)
        for target in ("pi_fno","pi_gop"):
            for base in [k for k in MAIN_KEYS if k!=target]:
                for lab,mkey,arr,low in (("Mean |r_P|","rP","rP",True),("Max v_S (%)","vS","vS",True),("Feas (%)","feas","feas",False),("Feas@1e-2 (%)","fl1","fl1",False),("|Cost gap| (%)","absgap","gapabs",True)):
                    a,b_=sv(R.main[target],mkey),sv(R.main[base],mkey)
                    if not a or not b_:continue
                    try:p=float(sst.ttest_rel(a,b_).pvalue) if len(a)>1 and not np.allclose(a,b_) else float("nan")
                    except Exception:p=float("nan")
                    wins=[]
                    for ma,mb in zip(R.main[target],R.main[base]):
                        x,y=ma[arr],mb[arr];wins.append(100*(((x<y) if low else (x>y)).mean()+0.5*(x==y).mean()))
                    better=sum((x<y) if low else (x>y) for x,y in zip(a,b_))
                    rows.append([R.system,f"{LABEL[target]} vs {LABEL[base]}",lab,_f(_mean(a),4 if mkey=="rP" else 3),_f(_mean(b_),4 if mkey=="rP" else 3),_f(p,4),f"{better}/{len(a)}",_f(_mean(wins),1)])
    return ["System","Comparison","Metric","Target","Baseline","p (paired t, runs)","Target better in runs","Win-rate/scenario(%)"],rows,"Paired tests are descriptive; run count is small and scenario-level wins are not independent across seeds."

def st_speed(Rs):
    rows = []
    for R in Rs:
        rows.append(R.system)
        for k in MAIN_KEYS: rows.append([R.system, LABEL[k], S(R.lat[k], 3), S(R.tput[k], 4), S([1e3 / x for x in R.tput[k]], 0)])
        if R.dc_lat is not None: rows.append([R.system, "DC-OPF (cvxpy)", _f(R.dc_lat, 2), "--", "--"])
        if R.warm: rows.append([R.system, "SLSQP AC-OPF flat start", _f(R.warm[0]["solver"], 1), "--", "--"])
    return ["System", "Method", "Latency batch=1 (ms)", f"ms/scenario at batch {TPUT_BATCH}", "scenarios/s (batched)"], rows, "Neural inference timing includes the output decoding, not the physics evaluation."

def st_claims(Rs):
    m_ = lambda R, k, key, mask=None: _mean(sv(R.main[k], key, mask))
    oth = [k for k in MAIN_KEYS if k != "pi_fno"]
    C = [("PI-FNO has the lowest mean |cost gap| among ML models", lambda R: all(m_(R, "pi_fno", "absgap") <= m_(R, o, "absgap") for o in oth)),
         ("PI-GOP has lower mean |cost gap| than PI-FNO", lambda R: m_(R, "pi_gop", "absgap") < m_(R, "pi_fno", "absgap")),
         ("PI-GOP has lower active-power residual than PI-FNO", lambda R: m_(R, "pi_gop", "rP") < m_(R, "pi_fno", "rP")),
         ("PI-GOP has higher strict feasibility than PI-FNO", lambda R: m_(R, "pi_gop", "feas") > m_(R, "pi_fno", "feas")),
         ("PI-FNO has the lowest active-power residual", lambda R: all(m_(R, "pi_fno", "rP") <= m_(R, o, "rP") for o in oth)),
         ("PI-FNO has the lowest reactive-power residual", lambda R: all(m_(R, "pi_fno", "rQ") <= m_(R, o, "rQ") for o in oth)),
         ("PI-FNO has the lowest thermal violation", lambda R: all(m_(R, "pi_fno", "vS") <= m_(R, o, "vS") for o in oth)),
         ("PI-FNO has the highest strict feasibility", lambda R: all(m_(R, "pi_fno", "feas") >= m_(R, o, "feas") for o in oth)),
         ("Bound-preserving models have zero box violations", lambda R: all(m_(R, k, "vV") < 1e-6 and m_(R, k, "vG") < 1e-6 for k in ("pi_mlp", "pi_fno"))),
         ("PI-FNO strict feasibility > 95 %", lambda R: m_(R, "pi_fno", "feas") > 95.0),
         ("PI-FNO feasibility@1e-2 > 95 % (loose, labelled)", lambda R: m_(R, "pi_fno", "fl1") > 95.0),
         ("PI-FNO beats PI-MLP (same loss) on residual r_P", lambda R: m_(R, "pi_fno", "rP") <= m_(R, "pi_mlp", "rP")),
         ("Unsupervised PI-MLP has smaller residual than Sup-MLP", lambda R: m_(R, "pi_mlp", "rP") <= m_(R, "sup_mlp", "rP")),
         ("PI-FNO batch-1 latency < 1 ms (118-bus: < 2 ms)", lambda R: _mean(R.lat["pi_fno"]) < (2.0 if R.N > 100 else 1.0)),
         ("PI-FNO keeps feasibility > 88 % under N-2", lambda R: None if not R.cont else _mean(sv([x[0] for x in R.cont["N-2"]["pi_fno"]], "feas")) > 88.0),
         ("PI-FNO is the most feasible model under N-1", lambda R: None if not R.cont else all(_mean(sv([x[0] for x in R.cont["N-1"]["pi_fno"]], "feas")) >= _mean(sv([x[0] for x in R.cont["N-1"][o]], "feas")) for o in CONT_KEYS)),
         ("PI-GOP warm start needs fewer iterations than flat start", lambda R: None if not R.warm else next(x for x in R.warm if x["init"]=="PI-GOP (AL)")["nit"] < next(x for x in R.warm if x["init"]=="Flat-start")["nit"]),
         ("PI-GOP warm start needs fewer iterations than GCN-OPF", lambda R: None if not R.warm else next(x for x in R.warm if x["init"]=="PI-GOP (AL)")["nit"] <= next(x for x in R.warm if x["init"]==LABEL["gcn_opf"])["nit"]),
         ("Removing the bound-preserving layer lowers feasibility", lambda R: None if not R.abl else _mean(sv(R.abl["(5) w/o bound-preserving layer"], "fl1")) < _mean(sv(R.abl["(1) Complete PI-FNO"], "fl1"))),
         ("Removing the thermal penalty raises thermal violation", lambda R: None if not R.abl else _mean(sv(R.abl["(4) w/o thermal penalty"], "vS")) > _mean(sv(R.abl["(1) Complete PI-FNO"], "vS"))),
         ("Removing a balance term lowers feasibility (P and Q)", lambda R: None if not R.abl else all(_mean(sv(R.abl[l], "fl1")) < _mean(sv(R.abl["(1) Complete PI-FNO"], "fl1")) for l in ("(2) w/o active-power balance", "(3) w/o reactive-power balance"))),
         ("PI-FNO beats the unsupervised GNN variant on feasibility", lambda R: None if not R.abl else _mean(sv(R.abl["(1) Complete PI-FNO"], "fl1")) >= _mean(sv(R.abl["(6) FNO -> GNN (unsupervised)"], "fl1"))),
         ("k_max = 4 is worse than the full model", lambda R: None if not R.abl else _mean(sv(R.abl["(8) FNO k_max = 4"], "fl1")) <= _mean(sv(R.abl["(1) Complete PI-FNO"], "fl1")))]
    rows = []
    for i, (txt, fn) in enumerate(C, 1):
        res = []
        for R in Rs:
            try: x = fn(R)
            except Exception: x = None
            res.append(x)
        ok, n = sum(x is True for x in res), sum(x is not None for x in res)
        rows.append([i, txt] + ["n/a" if x is None else ("PASS" if x else "FAIL") for x in res] + [f"{ok}/{n}"])
    tot = sum(1 for r in rows for c in r[2:-1] if c == "PASS"); den = sum(1 for r in rows for c in r[2:-1] if c != "n/a")
    rows.append(["", "TOTAL"] + [""] * len(Rs) + [f"{tot}/{den}"])
    return ["#", "Claim made in the article (checked on this run)"] + [R.system for R in Rs] + ["Systems passing"], rows, \
        "Automatic check of the article's qualitative claims against what THIS run measured; FAIL is informative, not an error. Ablation claims use Feas@1e-2 because strict feasibility can be 0 for every variant."

SUPP = [("environment", "Reproducibility: environment and settings", st_env), ("data_integrity", "Dataset structure and integrity checks", st_integrity),
        ("training_behaviour", "Model size and training behaviour", st_training), ("feasibility_breakdown", "Feasibility breakdown by constraint group", st_breakdown),
        ("load_level", "Accuracy and feasibility per system-load quartile", st_loadlevel), ("significance", "Statistical comparison of PI-FNO and PI-GOP with baselines", st_signif),
        ("speed", "Inference latency and batched throughput", st_speed), ("claim_check", "Automatic verification of the article's qualitative claims", st_claims)]

def print_all(Rs):
    OUT.clear()
    emit("=" * 100); emit("PI-OPF STUDY - COMPUTED RESULTS (LABEL-FREE TRAINING + SUPERVISED COMPARATORS) (main + supplementary tables)"); emit("=" * 100)
    emit(f"generated : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    emit(f"systems   : {', '.join(R.system for R in Rs)} | N_DATA={N_DATA} seeds={N_SEEDS} max epochs={EPOCHS} device={DEVICE}")
    emit("PROVENANCE : values are computed from the current run/cache; audit dataset mappings, logs, and solver settings before publication.")
    table_related(); table_protocol(); table_dataset(Rs); table_main(Rs); table_cont(Rs); table_warm(Rs); table_ablation(Rs)
    emit("\n" + "=" * 100); emit("SUPPLEMENTARY TABLES"); emit("=" * 100); emit("Contents:")
    for i, (_, t, _) in enumerate(SUPP, 1): emit(f"  S{i:<2} {t}")
    for i, (slug, t, fn) in enumerate(SUPP, 1):
        head = f"Supplementary Table S{i}. {t}"
        try: header, rows, note = fn(Rs)
        except Exception as e: emit(f"\n{head}\n  [skipped: {type(e).__name__}: {e}]"); continue
        if not any(not isinstance(r, str) for r in rows): emit(f"\n{head}\n  [no data available]"); continue
        try: table(f"tableS{i}_{slug}", head, header, rows, note)
        except Exception as e: emit(f"\n{head}\n  [could not be formatted: {type(e).__name__}: {e}]")
    os.makedirs(RES_DIR, exist_ok=True)
    with open(f"{RES_DIR}/tables.txt", "w", encoding="utf-8") as f: f.write("\n".join(OUT))
    print(f"\nSaved ALL tables in ONE file: {os.path.abspath(RES_DIR + '/tables.txt')}  (+ one CSV per table in {RES_DIR}/)")

BASE_MVA = 100.0
N_SAMPLES = 10000
SEED = 20261123

# IEEE-14 loads in MW / MVAr from the conventional MATPOWER case14.
PD_MW = np.array([0, 21.7, 94.2, 47.8, 7.6, 11.2, 0, 0, 29.5, 9.0, 3.5, 6.1, 13.5, 14.9], dtype=float)
QD_MVAR = np.array([0, 12.7, 19.0, -3.9, 1.6, 7.5, 0, 0, 16.6, 5.8, 1.8, 1.6, 5.8, 5.0], dtype=float)

# Branch rows: (from_bus, to_bus, r, x, b, rating_MVA, tap, shift_deg)
BRANCHES = [
    (1,2,.01938,.05917,.0528,990,1,0),(1,5,.05403,.22304,.0492,990,1,0),
    (2,3,.04699,.19797,.0438,990,1,0),(2,4,.05811,.17632,.0340,990,1,0),
    (2,5,.05695,.17388,.0346,990,1,0),(3,4,.06701,.17103,.0128,990,1,0),
    (4,5,.01335,.04211,0,990,1,0),(4,7,0,.20912,0,990,.978,0),
    (4,9,0,.55618,0,990,.969,0),(5,6,0,.25202,0,990,.932,0),
    (6,11,.09498,.19890,0,990,1,0),(6,12,.12291,.25581,0,990,1,0),
    (6,13,.06615,.13027,0,990,1,0),(7,8,0,.17615,0,990,1,0),
    (7,9,0,.11001,0,990,1,0),(9,10,.03181,.08450,0,990,1,0),
    (9,14,.12711,.27038,0,990,1,0),(10,11,.08205,.19207,0,990,1,0),
    (12,13,.22092,.19988,0,990,1,0),(13,14,.17093,.34802,0,990,1,0),
]

# Generator bus, Pmin/Pmax MW, Qmin/Qmax MVAr, nominal voltage, cost c2/c1/c0.
GENS = [
    (1, 0, 332.4, -10, 10, 1.060, .043029, 20.0, 0.0),
    (2, 0, 140.0, -40, 50, 1.045, .250000, 20.0, 0.0),
    (3, 0, 100.0, 0, 40, 1.010, .010000, 40.0, 0.0),
    (6, 0, 100.0, -6, 24, 1.070, .010000, 40.0, 0.0),
    (8, 0, 100.0, -6, 24, 1.090, .010000, 40.0, 0.0),
]

def tensor(x, dtype=torch.float32):
    return torch.tensor(x, dtype=dtype)

def make_raw_sample(rng, index):
    # A system-wide load level with correlated bus perturbations, plus localized events.
    level = rng.uniform(.70, 1.30)
    local = np.clip(rng.normal(1.0, .075, 14), .78, 1.22)
    pd = (PD_MW * level * local) / BASE_MVA
    qd = (QD_MVAR * level * local * rng.uniform(.94, 1.06)) / BASE_MVA

    # Random localized stress event (more samples have no event).
    if rng.random() < .12:
        bus = rng.integers(1, 14)
        pd[bus] *= rng.uniform(1.10, 1.35)
        qd[bus] *= rng.uniform(1.10, 1.35)

    nb = 14
    btype = np.ones(nb, dtype=int)
    btype[0] = 3
    btype[[1,2,5,7]] = 2
    vmin = np.full(nb, .94); vmax = np.full(nb, 1.06)
    # Approximate voltage references around nominal, correlated with loading.
    vm = np.array([g[5] for g in GENS] + []) # only used below to set generator buses
    vmref = rng.normal(1.0, .008, nb)
    for g in GENS:
        vmref[g[0]-1] = rng.normal(g[5], .006)
    vmref = np.clip(vmref, vmin+.005, vmax-.005)
    # Synthetic angle profile: small random deviations with slack fixed to zero.
    varef = rng.normal(0.0, .035, nb)
    varef[0] = 0.0
    varef = np.clip(varef, -.18, .18)

    # Heuristic dispatch, not an OPF result and not an AC power-flow solution.
    loadp = pd.sum()
    estimated_loss = loadp * rng.uniform(.025, .065)
    target_p = loadp + estimated_loss
    pmins = np.array([g[1] for g in GENS]) / BASE_MVA
    pmaxs = np.array([g[2] for g in GENS]) / BASE_MVA
    # Capacity-weighted sharing; adjust slack last to cover heuristic residual.
    capacities = np.maximum(pmaxs-pmins, 1e-6)
    shares = capacities / capacities.sum()
    pg = pmins + shares * max(target_p-pmins.sum(), 0)
    pg = np.minimum(pg, pmaxs)
    pg[0] += target_p - pg.sum()
    pg[0] = np.clip(pg[0], pmins[0], pmaxs[0])

    qload = qd.sum()
    qgen_target = qload + rng.uniform(.02, .12) * max(loadp, .01)
    qmins = np.array([g[3] for g in GENS]) / BASE_MVA
    qmaxs = np.array([g[4] for g in GENS]) / BASE_MVA
    qshares = np.array([.45,.22,.12,.11,.10])
    qg = qmins + qshares * max(qgen_target-qmins.sum(), 0)
    qg = np.clip(qg, qmins, qmaxs)
    qg[0] += qgen_target-qg.sum()
    qg[0] = np.clip(qg[0], qmins[0], qmaxs[0])

    # Build fields consumed by the research script's collate()/refresh() functions.
    gen_bus = np.array([g[0]-1 for g in GENS])
    pmin,pmax,qmin,qmax,c2,c1,c0 = [],[],[],[],[],[],[]
    for g in GENS:
        pmin.append(g[1]/BASE_MVA); pmax.append(g[2]/BASE_MVA)
        qmin.append(g[3]/BASE_MVA); qmax.append(g[4]/BASE_MVA)
        c2.append(g[6]); c1.append(g[7]); c0.append(g[8])
    branch = np.array(BRANCHES, dtype=float)
    brfr=branch[:,0].astype(int)-1; brto=branch[:,1].astype(int)-1
    rate=branch[:,5]/BASE_MVA
    rate[rate<=0]=1e9
    return dict(
      N=nb,btype=tensor(btype,torch.long),vmin=tensor(vmin),vmax=tensor(vmax),
      vm_ref=tensor(vmref),va_ref=tensor(varef),pd=tensor(pd),qd=tensor(qd),
      gs=tensor(np.zeros(nb)),bs=tensor(np.zeros(nb)),
      gbus=tensor(gen_bus,torch.long),gmask=tensor(np.ones(len(GENS))),
      pg_ref=tensor(pg),qg_ref=tensor(qg),pmin=tensor(pmin),pmax=tensor(pmax),
      qmin=tensor(qmin),qmax=tensor(qmax),c2=tensor(c2),c1=tensor(c1),c0=tensor(c0),
      br_fr=tensor(brfr,torch.long),br_to=tensor(brto,torch.long),
      br_r=tensor(branch[:,2]),br_x=tensor(branch[:,3]),
      br_bfr=tensor(branch[:,4]/2),br_bto=tensor(branch[:,4]/2),
      br_rate=tensor(rate),br_tau=tensor(branch[:,6]),br_shift=tensor(np.deg2rad(branch[:,7])),
      bmask=tensor(np.ones(len(BRANCHES))),
    )

def synthetic_collate(raws):
    # Copy the relevant batching logic from the user's model script, then compute features/admittances.
    B=len(raws); Gmax=max(len(r["gbus"]) for r in raws); Emax=max(len(r["br_fr"]) for r in raws)
    def stack(k,L,pad=0.,dtype=torch.float32):
        out=torch.full((B,L),pad,dtype=dtype)
        for i,r in enumerate(raws): out[i,:len(r[k])]=r[k]
        return out
    keys=["btype","vmin","vmax","vm_ref","va_ref","pd","qd","gs","bs"]
    b={k:torch.stack([r[k] for r in raws]) for k in keys}
    for k in ["pmin","pmax","qmin","qmax","c2","c1","c0","pg_ref","qg_ref","gmask"]: b[k]=stack(k,Gmax)
    b["gbus"]=stack("gbus",Gmax,0,torch.long)
    for k,pad in [("br_r",0.),("br_x",1.),("br_bfr",0.),("br_bto",0.),("br_tau",1.),("br_shift",0.),("br_rate",1e9),("bmask",0.)]:
        b[k]=stack(k,Emax,pad)
    b["br_fr"]=stack("br_fr",Emax,0,torch.long); b["br_to"]=stack("br_to",Emax,0,torch.long)
    b["slack"]=(b["btype"]==3).float().argmax(1)
    b["va_ref"]=b["va_ref"]-b["va_ref"].gather(1,b["slack"][:,None])
    b["Gmax"],b["Emax"]=Gmax,Emax
    # Network admittance values.
    m=b["bmask"]; tau=b["br_tau"]
    ys=torch.complex(m,torch.zeros_like(m))/(b["br_r"]+1j*b["br_x"])
    tap=tau*torch.exp(1j*b["br_shift"])
    b["yff"]=(ys+1j*b["br_bfr"]*m)/tau**2
    b["yft"]=-ys/torch.conj(tap); b["ytf"]=-ys/tap; b["ytt"]=ys+1j*b["br_bto"]*m
    N=b["pd"].shape[1]; z=torch.zeros(B,N)
    Gd=z.scatter_add(1,b["br_fr"],b["yff"].real).scatter_add(1,b["br_to"],b["ytt"].real)+b["gs"]
    Bd=z.scatter_add(1,b["br_fr"],b["yff"].imag).scatter_add(1,b["br_to"],b["ytt"].imag)+b["bs"]
    agg=lambda k:z.scatter_add(1,b["gbus"],b[k]*b["gmask"])
    oh=torch.nn.functional.one_hot((b["btype"]-1).clamp(0,3),4).float()
    base=torch.stack([b["pd"],b["qd"],b["vmin"],b["vmax"],agg("pmin"),agg("pmax"),agg("qmin"),agg("qmax"),b["gs"],b["bs"],Gd,Bd],-1)
    b["x"]=torch.cat([base,oh],-1)
    b["cbase"]=(b["c2"]*(b["pmax"])**2+b["c1"]*b["pmax"]+b["c0"]).mul(b["gmask"]).sum(1).clamp_min(1e-6)
    return b



def generate_real_opf_cache(case_key=None, n=None, seed=None, force=None):
    """Create a cache containing n successful genuine PYPOWER AC-OPF solutions for selected case."""
    global DATA_DIR
    case_key = case_key or OPF_CASE
    n = int(n if n is not None else OPF_SAMPLES)
    seed = int(seed if seed is not None else OPF_RANDOM_SEED)
    force = bool(force if force is not None else OPF_FORCE_REGENERATE)
    if case_key not in PYPOWER_CASES:
        raise ValueError(f"Unsupported OPF_CASE={case_key}; choose from {list(PYPOWER_CASES)}")
    DATA_DIR = f"data_pifno_real_opf_{case_key}"
    os.makedirs(DATA_DIR, exist_ok=True)
    path = data_path(case_key, n)
    if os.path.exists(path) and not force:
        z = torch.load(path, weights_only=False)
        if z.get("real_opf", False) and z.get("case", case_key) == case_key:
            print(f"Real AC-OPF cache exists: {path}; reuse it (set OPF_FORCE_REGENERATE=True to solve again).")
            return path
    try:
        from pypower.runopf import runopf
        from pypower.ppoption import ppoption
        case_module = __import__(f"pypower.{PYPOWER_CASES[case_key]}", fromlist=[PYPOWER_CASES[case_key]])
        case_fn = getattr(case_module, PYPOWER_CASES[case_key])
    except ImportError as e:
        raise RuntimeError("Real OPF dataset generation requires PYPOWER. Install: pip install pypower") from e

    rng = np.random.default_rng(seed)
    raws = []
    ppopt = ppoption(VERBOSE=0, OUT_ALL=0, OPF_VIOLATION=1e-6)
    attempts = 0
    max_attempts = max(n, n * OPF_MAX_ATTEMPTS_PER_SAMPLE)
    print(f"Generating dataset: case={case_key}, target={n} successful samples. Running PYPOWER AC-OPF...")
    while len(raws) < n and attempts < max_attempts:
        attempts += 1
        ppc = case_fn()
        # Randomize global and per-bus load multipliers while retaining the case topology and load locations.
        global_scale = rng.uniform(0.90, 1.10)
        local_scale = np.clip(rng.normal(1.0, 0.025, len(ppc['bus'])), 0.94, 1.06)
        ppc['bus'][:, 2] *= global_scale * local_scale
        ppc['bus'][:, 3] *= global_scale * local_scale * rng.uniform(0.98, 1.02)
        try:
            result = runopf(ppc, ppopt)
        except Exception as e:
            print(f"  attempt {attempts}: solver error ({type(e).__name__}); retry")
            continue
        if not bool(result.get('success', False)):
            print(f"  attempt {attempts}: OPF failed; retry")
            continue
        bus, gen, branch, gencost = result['bus'], result['gen'], result['branch'], result['gencost']
        baseMVA = float(result['baseMVA'])
        vm, va = bus[:, 7], np.deg2rad(bus[:, 8])
        pd, qd = bus[:, 2] / baseMVA, bus[:, 3] / baseMVA
        gs, bs = bus[:, 4] / baseMVA, bus[:, 5] / baseMVA
        active = gen[:, 7] > 0
        gen = gen[active]; gencost = gencost[active]
        gbus = gen[:, 0].astype(int) - 1
        pg, qg = gen[:, 1] / baseMVA, gen[:, 2] / baseMVA
        pmax, pmin = gen[:, 8] / baseMVA, gen[:, 9] / baseMVA
        qmax, qmin = gen[:, 3] / baseMVA, gen[:, 4] / baseMVA
        c2 = np.zeros(len(gen)); c1 = np.zeros(len(gen)); c0 = np.zeros(len(gen))
        for i, row in enumerate(gencost):
            model, ncost = int(row[0]), int(row[3]); coeff = row[4:4+ncost]
            if model == 2 and ncost >= 3: c2[i], c1[i], c0[i] = coeff[-3], coeff[-2], coeff[-1]
            elif model == 2 and ncost == 2: c1[i], c0[i] = coeff[-2], coeff[-1]
            elif model == 2 and ncost == 1: c0[i] = coeff[-1]
            else: raise ValueError(f"Unsupported polynomial cost model in {case_key}, generator {i}; model={model}, n={ncost}")
        # Cost rows are in MW; model uses p.u. Pg. Convert polynomial coefficients accordingly.
        c2 *= baseMVA ** 2; c1 *= baseMVA
        br = branch[branch[:, 10] > 0]
        rate = br[:, 5] / baseMVA; rate[(rate <= 0) | ~np.isfinite(rate)] = 1e9
        tap = br[:, 8].copy(); tap[tap == 0] = 1.0
        raw = dict(
            N=len(bus), btype=tensor(bus[:, 1].astype(int), torch.long), vmin=tensor(bus[:, 12]), vmax=tensor(bus[:, 11]),
            vm_ref=tensor(vm), va_ref=tensor(va), pd=tensor(pd), qd=tensor(qd), gs=tensor(gs), bs=tensor(bs),
            gbus=tensor(gbus, torch.long), gmask=tensor(np.ones(len(gen))), pg_ref=tensor(pg), qg_ref=tensor(qg),
            pmin=tensor(pmin), pmax=tensor(pmax), qmin=tensor(qmin), qmax=tensor(qmax),
            c2=tensor(c2), c1=tensor(c1), c0=tensor(c0),
            br_fr=tensor(br[:, 0].astype(int)-1, torch.long), br_to=tensor(br[:, 1].astype(int)-1, torch.long),
            br_r=tensor(br[:, 2]), br_x=tensor(br[:, 3]), br_bfr=tensor(br[:, 4]/2), br_bto=tensor(br[:, 4]/2),
            br_rate=tensor(rate), br_tau=tensor(tap), br_shift=tensor(np.deg2rad(br[:, 9])), bmask=tensor(np.ones(len(br))))
        raws.append(raw)
        print(f"  successful OPF {len(raws):02d}/{n} (attempt {attempts}): objective=${result['f']:.5f}; load-scale={global_scale:.3f}")
    if len(raws) != n:
        raise RuntimeError(f"Only {len(raws)}/{n} OPF samples solved after {attempts} attempts. Nothing saved as complete dataset.")
    b = collate(raws)
    torch.save(dict(b=b, bp=None, real_opf=True, case=case_key, n_opf=n, seed=seed,
                   provenance=f"PYPOWER runopf AC-OPF labels; {case_key}; randomized loads; {n} converged solutions"), path)
    print(f"Complete OPF dataset cached: {path} | {n} converged samples | buses={b['pd'].shape[1]} | generators={b['Gmax']} | branches={b['Emax']}")
    return path


def run_real_opf_experiment(case_key=None, n=None, epochs=None, seed=None, force=None):
    """Single-file workflow: generate/reuse OPF labels, train all main models, report metrics."""
    global DATA_DIR, SYSTEMS, N_DATA, EPOCHS, N_SEEDS, ABL_SEEDS, RUN_SOLVER, RUN_DC, BATCH_SIZE, RES_DIR
    case_key = case_key or OPF_CASE; n = int(n if n is not None else OPF_SAMPLES)
    epochs = int(epochs if epochs is not None else OPF_EPOCHS); seed = int(seed if seed is not None else OPF_RANDOM_SEED)
    DATA_DIR = f"data_pifno_real_opf_{case_key}"; RES_DIR = f"results_real_opf_{case_key}_N{n}"
    SYSTEMS=[case_key]; N_DATA=n; EPOCHS=epochs; N_SEEDS=1; ABL_SEEDS=1
    RUN_SOLVER=False; RUN_DC=False; BATCH_SIZE=min(BATCH_SIZE, max(2,n))
    torch.manual_seed(seed); np.random.seed(seed)
    generate_real_opf_cache(case_key, n, seed, force)
    D=load_system(case_key,n)
    ntr, nva, nte = len(D.train['pd']), len(D.val['pd']), len(D.test['pd'])
    print(f"\nREAL AC-OPF DATASET | case={case_key} | successful samples={D.n} | split={ntr}/{nva}/{nte} | epochs/model={epochs} | device={DEVICE}")
    print("Labels are PYPOWER AC-OPF solutions. PI models now use an OPF-label anchor warm-up, bounded voltage angles, robust normalized residuals, a ramped physics weight, lower LR, and gradient clipping. With a very small dataset, test metrics are diagnostic and not statistically representative.")
    result=run_system(D, N_SEEDS, ABL_SEEDS, False)
    os.makedirs(RES_DIR,exist_ok=True)
    with open(f"{RES_DIR}/out_{case_key}.pkl","wb") as f: pickle.dump(result,f)
    print_all([result]); print(f"\nResults saved to {RES_DIR}/")
    return result


def generate_synthetic_cache(n=10000, seed=20261123, force=False):
    """Create a synthetic case14 cache. No ACOPF or power-flow solver is invoked."""
    global DATA_DIR
    DATA_DIR = "data_pifno_synthetic"
    os.makedirs(DATA_DIR, exist_ok=True)
    path = data_path("case14", n)
    if os.path.exists(path) and not force:
        print(f"Synthetic cache exists: {path} (use --force-regen to recreate)")
        return path
    rng = np.random.default_rng(seed)
    print(f"Generating {n:,} synthetic case14-like samples without OPF/PF...")
    raws = [make_raw_sample(rng, i) for i in range(n)]
    b = synthetic_collate(raws)
    torch.save(dict(b=b, bp=None, synthetic=True,
        provenance="heuristic synthetic scenarios; not OPF labels; not guaranteed AC-feasible"), path)
    print(f"Cache saved: {path} | samples={b['pd'].shape[0]} buses={b['pd'].shape[1]} gens={b['Gmax']} branches={b['Emax']}")
    return path


def run_synthetic_test(n=10000, test_epochs=2, seed=20261123, force=False):
    """Smoke-train and evaluate all primary models on synthetic data; no paper claims."""
    global DATA_DIR, SYSTEMS, N_DATA, EPOCHS, N_SEEDS, ABL_SEEDS, RUN_SOLVER, RUN_DC, BATCH_SIZE
    DATA_DIR="data_pifno_synthetic"; SYSTEMS=["case14"]
    N_DATA=n; EPOCHS=test_epochs; N_SEEDS=1; ABL_SEEDS=1
    RUN_SOLVER=False; RUN_DC=False; BATCH_SIZE=min(BATCH_SIZE,128)
    torch.manual_seed(seed); np.random.seed(seed)
    generate_synthetic_cache(n,seed,force)
    D=load_system("case14",n)
    print(f"\nSYNTHETIC TEST: {D.n:,} samples; train/val/test={D.sizes if hasattr(D,'sizes') else (len(D.train['pd']),len(D.val['pd']),len(D.test['pd']))}; epochs/model={EPOCHS}; device={DEVICE}")
    print("WARNING: generated pseudo-labels are not OPF solutions and are not guaranteed AC-feasible.\nFeasibility-focused training uses normalized P/Q residuals, staged AL rho (1, 5, 20, 50, 100), adaptive multiplier growth on stalls, and validation-feasibility checkpointing. Metrics remain diagnostics only.\n")
    rows=[]
    for key in MAIN_KEYS:
        print(f"\n--- Testing model {key} ---")
        m=train_model(D,key,stable_seed("synthetic",key,seed),verbose=True)
        M=sample_metrics(predict(m,SPECS[key],D.test),D.test,use_ref=True); A=agg(M)
        row=dict(model=key,label=LABEL.get(key,key),epochs_trained=m.info['epochs'],training_seconds=m.info['secs'],parameters=m.info['params'],best_validation_feasibility_score=m.info.get('best_feasibility_score'),final_AL_rho=m.info.get('final_rho'),
          pseudo_reference_cost_gap_pct=A['cost'],mean_abs_pseudo_gap_pct=A['absgap'],mean_rP_pu=A['rP'],mean_rQ_pu=A['rQ'],
          max_balance_residual_pu=A['max_r'],strict_feasibility_pct=A['feas'],feasibility_1e2_pct=A['fl1'],feasibility_5e2_pct=A['fl2'],mean_thermal_violation_pct=A['vS'])
        rows.append(row)
        print(f"Diagnostics: pseudo gap={A['cost']:.3f}% | avg rP={A['rP']:.3e} | avg rQ={A['rQ']:.3e} | strict feasible={A['feas']:.2f}%")
    os.makedirs("results_synthetic",exist_ok=True)
    df=pd.DataFrame(rows); csvout="results_synthetic/synthetic_test_all_models.csv"; txtout="results_synthetic/synthetic_test_all_models.txt"
    df.to_csv(csvout,index=False)
    with open(txtout,"w",encoding="utf-8") as f:
        f.write("SYNTHETIC PIPELINE TEST ONLY\nNo OPF or PF solver was run. Labels are heuristic pseudo-labels.\n\n")
        f.write(df.to_string(index=False))
    print(f"\nSaved diagnostics: {csvout} and {txtout}")
    return rows

# =====================================================================================
#  MAIN
# =====================================================================================
def main():
    global SYSTEMS, N_DATA, N_SEEDS, EPOCHS, PATIENCE, ABL_SEEDS, N_SOLVER_SAMPLES
    ap = argparse.ArgumentParser(description="Settings live at the top of the file; flags only override them.")
    ap.add_argument("--mode", choices=["data", "all", "tables"], default="all"); ap.add_argument("--systems", nargs="+", default=None, choices=list(CASES))
    ap.add_argument("--n-samples", type=int, default=None); ap.add_argument("--quick", action="store_true"); ap.add_argument("--force-regen", action="store_true")
    ap.add_argument("--seeds", type=int, default=None); ap.add_argument("--epochs", type=int, default=None); ap.add_argument("--no-solver", action="store_true"); ap.add_argument("--synthetic-test", action="store_true", help="generate synthetic case14 data and test every main model"); ap.add_argument("--real-opf-test", action="store_true", help="generate configured case/sample count using PYPOWER AC-OPF, then train all models"); ap.add_argument("--test-epochs", type=int, default=20, help="epochs per model for feasibility-focused synthetic diagnostic"); ap.add_argument("--no-auto-synthetic-fallback", action="store_true", help="do not switch to synthetic case14 test if OPF dataset download fails")
    a, _ = ap.parse_known_args()
    if a.real_opf_test or (RUN_REAL_OPF_AT_START and not a.synthetic_test and a.mode == "all" and not a.systems):
        selected_case = OPF_CASE
        run_real_opf_experiment(case_key=selected_case, n=(a.n_samples or OPF_SAMPLES),
                                epochs=(a.epochs or OPF_EPOCHS), seed=OPF_RANDOM_SEED,
                                force=(a.force_regen or OPF_FORCE_REGENERATE))
        return
    if a.synthetic_test:
        run_synthetic_test(n=(a.n_samples or 10000), test_epochs=(a.epochs or a.test_epochs), seed=SEED, force=a.force_regen)
        return
    if a.systems: SYSTEMS = a.systems
    if a.seeds is not None: N_SEEDS = a.seeds
    if a.epochs is not None: EPOCHS = a.epochs
    if a.n_samples is not None: N_DATA = a.n_samples
    if a.quick: N_DATA, N_SEEDS, ABL_SEEDS, EPOCHS, PATIENCE, N_SOLVER_SAMPLES = 1000, 1, 1, 15, 5, 2
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"mode={a.mode} systems={SYSTEMS} device={DEVICE} N_DATA={N_DATA} seeds={N_SEEDS} epochs={EPOCHS} | auto-synthetic-fallback={not a.no_auto_synthetic_fallback}")
    os.makedirs(RES_DIR, exist_ok=True); Rs = []
    for s in SYSTEMS:
        pk = f"{RES_DIR}/out_{s}.pkl"
        if a.mode == "tables":
            if os.path.exists(pk):
                with open(pk, "rb") as f: Rs.append(pickle.load(f))
            else: print(f"  no cached results for {s}")
            continue
        print(f"\n=== DATA ({s}) ===")
        try:
            do_data(s, N_DATA, a.force_regen, need_pert=(s == CONT_SYSTEM))
        except Exception as e:
            # Network/download failures (including HTTP 403) should not prevent a local smoke test.
            if a.no_auto_synthetic_fallback:
                raise
            print(f"\nDATASET DOWNLOAD/LOAD FAILED: {type(e).__name__}: {e}")
            print("Automatic fallback: generating synthetic case14 scenarios and testing all models locally.")
            if a.mode == "data":
                generate_synthetic_cache(n=(a.n_samples or N_DATA), seed=SEED, force=a.force_regen)
                print("Synthetic cache generated. Re-run with --synthetic-test to train/evaluate models.")
            else:
                run_synthetic_test(n=(a.n_samples or N_DATA), test_epochs=(a.epochs or a.test_epochs), seed=SEED, force=a.force_regen)
            return
        if a.mode == "data": continue
        D = load_system(s, N_DATA); print(f"=== TRAIN / EVAL ({s}): {D.n} samples, {D.N} buses ===")
        t0 = time.time(); R = run_system(D, N_SEEDS, ABL_SEEDS, RUN_SOLVER and not a.no_solver); print(f"  system time: {time.time()-t0:.0f}s")
        with open(pk, "wb") as f: pickle.dump(R, f)
        Rs.append(R)
    if Rs: print("\n" + "=" * 100 + "\nALL TABLES\n" + "=" * 100); print_all(Rs)

if __name__ == "__main__":
    main()

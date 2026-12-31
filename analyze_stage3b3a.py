import argparse, zipfile, io, json, hashlib
import numpy as np
from pathlib import Path

def analyze(root):
    out = {}
    for path in sorted(Path(root).glob("*.zip")):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not name.endswith("/per_case.npz"):
                    continue
                regime = name.split("/")[-2]
                assert regime not in out
                a = np.load(io.BytesIO(z.read(name)), allow_pickle=False)
                valid = a["counter__valid"]
                b = a["counter__benefit"][valid]
                l = a["counter__local_error"][valid]
                n,t = b.shape
                assert (n,t)==(100,20) and np.isfinite(b).all() and np.isfinite(l).all()
                assert not a["counter__extra_fallback"][valid].any()
                row = np.arange(n)
                fixed = np.argmax(b.mean(0))
                loo = np.argmax(b.sum(0)-b,axis=1)
                oracle = b.max(1)
                local = b[row,l.argmax(1)]
                values = dict(first=b[:,0],last=b[:,-1],random_expected=b.mean(1),
                              local_max=local,fixed_loo=b[row,loo],oracle=oracle)
                rng = np.random.default_rng(331)
                idx = rng.integers(n,size=(10000,n))
                def ci(x):
                    return np.quantile(x[idx].mean(1),[.025,.975]).tolist()
                out[regime] = dict(
                    archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    n=n,steps=t,fixed_step=int(fixed+1),
                    loo_step_counts=np.bincount(loo+1,minlength=t+1)[1:].tolist(),
                    mean_benefit_by_step=b.mean(0).tolist(),
                    policies={k:dict(mean=float(v.mean()),ci95=ci(v),
                        harm_fraction=float((v<0).mean()) if k!="random_expected" else float((b<0).mean()),
                        oracle_gap=float((oracle-v).mean()),oracle_gap_ci95=ci(oracle-v)) for k,v in values.items()},
                    fixed_vs_local=dict(mean=float((values["fixed_loo"]-local).mean()),ci95=ci(values["fixed_loo"]-local)),
                    fixed_oracle_ratio=float(values["fixed_loo"].mean()/oracle.mean()),
                    fixed_oracle_ratio_ci95=np.quantile(values["fixed_loo"][idx].mean(1)/oracle[idx].mean(1),[.025,.975]).tolist())
    assert set(out)=={"id","mild","strong"}
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archives")
    p.add_argument("output")
    a=p.parse_args()
    Path(a.output).write_text(json.dumps(analyze(a.archives),indent=2)+"\n")

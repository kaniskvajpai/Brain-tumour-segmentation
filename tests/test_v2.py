import tempfile
import io
import json
import tarfile
from pathlib import Path
import unittest
import numpy as np
try:
    import nibabel as nib
except ImportError:
    nib = None
from mri_v2.data import prepare, read_cache, case_arrays, split_cases


def fixtures(root):
    root=Path(root)
    (root/"imagesTr").mkdir(parents=True)
    (root/"labelsTr").mkdir()
    for i in range(8):
        x=np.zeros((32,32,4,4),np.float32)
        y=np.zeros((32,32,4),np.uint8)
        for z in (1,2,3):
            x[3:29,3:29,z,:]=.2
        y[6+i:12+i,10:16,2]=1
        x[...,0]+=y*0.8
        for j in range(1,4): x[...,j]+=y*(.1*j)
        name=f"BRATS_{i:03}.nii.gz"
        nib.save(nib.Nifti1Image(x,np.eye(4)),root/"imagesTr"/name)
        nib.save(nib.Nifti1Image(y,np.eye(4)),root/"labelsTr"/name)


class V2Test(unittest.TestCase):
    def test_split(self):
        ids=[f"case_{i}" for i in range(20)]
        s=split_cases(ids)
        self.assertEqual(s,split_cases(list(reversed(ids))))
        self.assertEqual(len(set(sum(s.values(),[]))),20)
        self.assertEqual(sum(map(len,s.values())),20)

    def test_fetch_archive_subset(self):
        from mri_v2.fetch import fetch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = [f"BRATS_{i:03}.nii.gz" for i in range(484)]
            meta = {"licence":"CC-BY-SA 4.0","numTraining":484,
                    "training":[{"image":"./imagesTr/"+n,"label":"./labelsTr/"+n} for n in names]}
            chosen = sorted(np.random.default_rng(42).permutation(sorted(names)).tolist()[:8])
            with tarfile.open(root/"fake.tar","w") as tar:
                def add(path, payload):
                    entry=tarfile.TarInfo(path)
                    entry.size=len(payload)
                    tar.addfile(entry,io.BytesIO(payload))
                add("Task01_BrainTumour/dataset.json",json.dumps(meta).encode())
                for folder in ("imagesTr","labelsTr"):
                    for name in chosen:
                        add("Task01_BrainTumour/"+folder+"/"+name,b"fixture bytes only")
            fetch(root/"out",max_cases=8,archive=root/"fake.tar")
            for folder in ("imagesTr","labelsTr"):
                self.assertEqual(sorted(p.name for p in (root/"out"/folder).glob("*")),chosen)

    @unittest.skipUnless(nib is not None, "Install requirements-v2.txt for NIfTI test")
    def test_prepare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fixtures(root/"data")
            m=prepare(root/"data",root/"cache",32,1,scope="synthetic-fixture")
            self.assertEqual(m,read_cache(root/"cache"))
            for split,cases in m["cases"].items():
                x,y,z=case_arrays(root/"cache",split,cases[0])
                self.assertEqual(x.shape,(3,32,32,4))
                self.assertEqual(y.shape,(3,32,32,1))
                self.assertEqual(z.tolist(),[1,2,3])
                self.assertEqual(set(np.unique(y)),{0,1})
                self.assertTrue(np.isfinite(x).all())

if __name__=="__main__":
    unittest.main()

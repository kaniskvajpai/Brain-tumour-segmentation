"""Stream the official MSD archive; retain selected image/mask pairs only."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
from urllib.request import urlopen
import numpy as np

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
PREFIX = "Task01_BrainTumour"


def fetch(output, max_cases=None, seed=42, archive=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/"imagesTr").mkdir()
    (output/"labelsTr").mkdir()
    selected = None
    wanted = set()
    found = set()
    source = open(archive, "rb") if archive else urlopen(URL, timeout=120)
    with source, tarfile.open(fileobj=source, mode="r|*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            path = PurePosixPath(member.name)
            if path.as_posix() == PREFIX + "/dataset.json":
                raw = tar.extractfile(member).read()
                d = json.loads(raw)
                if d.get("licence") != "CC-BY-SA 4.0" or d.get("numTraining") != 484:
                    raise ValueError("Unexpected dataset metadata or licence; verify provenance.")
                pairs = {}
                for row in d["training"]:
                    im=PurePosixPath(row["image"])
                    lab=PurePosixPath(row["label"])
                    if (im.parts != ("imagesTr", im.name) or lab.parts != ("labelsTr", lab.name)
                        or im.name != lab.name or not re.fullmatch(r"BRATS_\d+\.nii\.gz",im.name)):
                        raise ValueError("Unexpected dataset manifest entry")
                    pairs[im.name]=(im.as_posix(),lab.as_posix())
                if len(pairs)!=484:
                    raise ValueError("Unexpected case count")
                ids=np.random.default_rng(seed).permutation(sorted(pairs)).tolist()
                if max_cases is not None:
                    if not 8 <= max_cases <= len(ids):
                        raise ValueError("Invalid --max-cases")
                    ids=ids[:max_cases]
                selected=sorted(ids)
                wanted={item for case in selected for item in pairs[case]}
                (output/"dataset.json").write_bytes(raw)
                (output/"selection.json").write_text(json.dumps({"source":URL,"licence":d["licence"],"seed":seed,
                                                                 "chosen":selected,"available":len(pairs)},indent=2))
                print(f"Selecting {len(selected)} of {len(pairs)} cases. Archive stream can be 7.6 GB.",flush=True)
            elif len(path.parts)==3 and path.parts[0]==PREFIX and selected is not None:
                relative=PurePosixPath(*path.parts[1:]).as_posix()
                if relative in wanted:
                    if relative in found:
                        raise ValueError("Duplicate archive member")
                    # No tar.extract(); only allow exact manifest filenames under fixed output folders.
                    with (output/relative).open("xb") as out:
                        shutil.copyfileobj(tar.extractfile(member),out)
                    found.add(relative)
                    print(f"{len(found)}/{len(wanted)} {relative}",flush=True)
                    if found==wanted:
                        break
    if not wanted or found != wanted:
        raise RuntimeError("Incomplete archive; retry into a fresh directory")
    print("All selected MRI image/mask pairs saved.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    p.add_argument("--max-cases",type=int)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--archive",help="Optional downloaded official Task01_BrainTumour.tar")
    a=p.parse_args()
    fetch(a.output,a.max_cases,a.seed,a.archive)

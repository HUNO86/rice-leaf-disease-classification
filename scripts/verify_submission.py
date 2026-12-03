import sys

import pandas as pd

def main(new_path: str, orig_path: str) -> None:
    new = pd.read_csv(new_path)
    orig = pd.read_csv(orig_path)
    m = new.merge(orig, on="image_id", suffixes=("_new", "_orig"), how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    same = int((both.label_new == both.label_orig).sum())
    print(f"rows: new={len(new)} original={len(orig)} common={len(both)}")
    print(f"identical predictions: {same}/{len(orig)} ({100 * same / len(orig):.2f}%)")
    diff = both[both.label_new != both.label_orig]
    if len(diff):
        print(diff[["image_id", "label_orig", "label_new"]].head(20).to_string(index=False))
    sys.exit(0 if same == len(orig) == len(new) else 1)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

"""Optional local text enrichment. No descriptions are included in the repository."""

import argparse
from pathlib import Path

import pandas as pd

MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
LABELS = {
    "lujo": "score_lujo",
    "económico": "score_economico",
    "ideal para familias": "score_ideal_para_familias",
    "viaje de negocios": "score_viaje_de_negocios",
    "ubicación céntrica": "score_ubicacion_centrica",
}


def enrich(frame, classifier):
    texts = frame["description_es_v2"].fillna("").astype(str).str.strip()
    result = frame.drop(columns=["description_es_v2"]).copy()
    for col in LABELS.values():
        result[col] = float("nan")
    valid = texts[texts.str.len() >= 20].str.slice(stop=1000)
    for start in range(0, len(valid), 100):
        batch = valid.iloc[start : start + 100]
        outputs = classifier(
            batch.tolist(),
            candidate_labels=list(LABELS),
            multi_label=True,
            batch_size=32,
        )
        for index, row in zip(batch.index, outputs, strict=True):
            scores = dict(zip(row["labels"], row["scores"], strict=True))
            for label, column in LABELS.items():
                result.at[index, column] = scores[label]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    import torch
    from transformers import pipeline

    classifier = pipeline(
        "zero-shot-classification",
        model=MODEL,
        revision=REVISION,
        device=0 if torch.cuda.is_available() else -1,
        trust_remote_code=False,
    )
    output = Path(__file__).resolve().parents[1] / "artifacts" / "enriched.csv"
    output.parent.mkdir(exist_ok=True)
    enriched = enrich(pd.read_csv(args.data), classifier)
    enriched.to_csv(output, index=False)
    print(f"Saved {len(enriched)} rows to {output}")


if __name__ == "__main__":
    main()

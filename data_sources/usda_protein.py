"""
Builds `protein_sources.xlsx`: a real, citable plant-vs-animal protein dataset from the
USDA FoodData Central "SR Legacy" release (public domain), for the SQL/analytics agent.

Sheets (each becomes a SQL table after `python -m ingestion.excel_to_sql`):
  foods              one row per food: category (plant/animal), group, macronutrients,
                     essential amino acids (mg per g protein), amino acid score and the
                     limiting amino acid against the FAO/WHO/UNU (2007) adult pattern.
  amino_acid_profile long format (food x amino acid) for grouped charts/comparisons.
  reference_pattern  the FAO/WHO/UNU 2007 adult requirement pattern used for scoring.

The amino acid score here is NOT corrected for digestibility (it is not PDCAAS/DIAAS);
it is the chemical score of the raw food's amino acid composition.

Usage:
    python -m data_sources.usda_protein
"""
from __future__ import annotations

import argparse
import csv
import io
import logging
import zipfile
from pathlib import Path

import httpx
import pandas as pd

from config.settings import settings

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

SR_LEGACY_ZIP = "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip"

# (USDA description, short name, category, group)
FOODS: list[tuple[str, str, str, str]] = [
    ("Soybeans, mature seeds, raw", "Soybean", "plant", "legume"),
    ("Peas, green, split, mature seeds, raw", "Pea (split)", "plant", "legume"),
    ("Lentils, raw", "Lentil", "plant", "legume"),
    ("Chickpeas (garbanzo beans, bengal gram), mature seeds, raw", "Chickpea", "plant", "legume"),
    ("Broadbeans (fava beans), mature seeds, raw", "Faba bean", "plant", "legume"),
    ("Mung beans, mature seeds, raw", "Mung bean", "plant", "legume"),
    ("Lupins, mature seeds, raw", "Lupin", "plant", "legume"),
    ("Beans, kidney, all types, mature seeds, raw", "Kidney bean", "plant", "legume"),
    ("Beans, black, mature seeds, raw", "Black bean", "plant", "legume"),
    ("Peanuts, all types, raw", "Peanut", "plant", "legume"),
    ("Soy protein isolate", "Soy protein isolate", "plant", "protein ingredient"),
    ("Soy protein concentrate, produced by alcohol extraction", "Soy protein concentrate", "plant", "protein ingredient"),
    ("Vital wheat gluten", "Wheat gluten", "plant", "protein ingredient"),
    ("Tofu, raw, firm, prepared with calcium sulfate", "Tofu (firm)", "plant", "processed plant food"),
    ("Quinoa, uncooked", "Quinoa", "plant", "pseudocereal"),
    ("Buckwheat", "Buckwheat", "plant", "pseudocereal"),
    ("Oats (Includes foods for USDA's Food Distribution Program)", "Oats", "plant", "cereal"),
    ("Rice, brown, long-grain, raw (Includes foods for USDA's Food Distribution Program)", "Brown rice", "plant", "cereal"),
    ("Wheat flour, whole-grain (Includes foods for USDA's Food Distribution Program)", "Whole wheat flour", "plant", "cereal"),
    ("Corn grain, yellow", "Maize", "plant", "cereal"),
    ("Sorghum grain", "Sorghum", "plant", "cereal"),
    ("Seeds, hemp seed, hulled", "Hemp seed", "plant", "seed"),
    ("Seeds, pumpkin and squash seed kernels, dried", "Pumpkin seed", "plant", "seed"),
    ("Seeds, sunflower seed kernels, dried", "Sunflower seed", "plant", "seed"),
    ("Nuts, almonds", "Almond", "plant", "nut"),
    ("Potatoes, flesh and skin, raw", "Potato", "plant", "tuber"),
    ("Seaweed, spirulina, dried", "Spirulina", "plant", "microalgae"),
    ("Beef, ground, 85% lean meat / 15% fat, raw (Includes foods for USDA's Food Distribution Program)", "Beef (ground)", "animal", "meat"),
    ("Pork, fresh, loin, whole, separable lean only, raw", "Pork loin", "animal", "meat"),
    ("Chicken, broiler or fryers, breast, skinless, boneless, meat only, raw", "Chicken breast", "animal", "poultry"),
    ("Fish, salmon, Atlantic, farmed, raw", "Salmon", "animal", "fish"),
    ("Egg, whole, raw, fresh", "Egg (whole)", "animal", "egg"),
    ("Egg, white, raw, fresh", "Egg white", "animal", "egg"),
    ("Milk, whole, 3.25% milkfat, with added vitamin D", "Cow milk (whole)", "animal", "dairy"),
    ("Cheese, cheddar (Includes foods for USDA's Food Distribution Program)", "Cheddar cheese", "animal", "dairy"),
    ("Cheese, cottage, lowfat, 2% milkfat", "Cottage cheese", "animal", "dairy"),
    ("Yogurt, Greek, plain, nonfat (Includes foods for USDA's Food Distribution Program)", "Greek yogurt", "animal", "dairy"),
    ("Whey, sweet, dried", "Whey (sweet, dried)", "animal", "protein ingredient"),
    ("Milk, dry, nonfat, regular, without added vitamin A and vitamin D", "Skim milk powder", "animal", "protein ingredient"),
]

NUTRIENTS = {  # USDA nutrient id -> column
    1003: "protein_g", 1008: "energy_kcal", 1004: "fat_g",
    1005: "carbohydrate_g", 1079: "fiber_g",
    1221: "histidine", 1212: "isoleucine", 1213: "leucine", 1214: "lysine",
    1215: "methionine", 1216: "cystine", 1217: "phenylalanine", 1218: "tyrosine",
    1211: "threonine", 1210: "tryptophan", 1219: "valine",
}

# FAO/WHO/UNU (2007) adult amino acid requirement pattern, mg per g protein
# (WHO Technical Report Series 935, Table 23).
REFERENCE_PATTERN = {
    "histidine": 15, "isoleucine": 30, "leucine": 59, "lysine": 45,
    "sulfur_amino_acids": 22, "aromatic_amino_acids": 38,
    "threonine": 23, "tryptophan": 6, "valine": 39,
}


def _read_csv(zf: zipfile.ZipFile, name: str) -> list[dict]:
    member = next(n for n in zf.namelist() if n.endswith("/" + name) or n == name)
    with zf.open(member) as fh:
        return list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8")))


def build_dataset(zip_bytes: bytes) -> dict[str, pd.DataFrame]:
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    foods = _read_csv(zf, "food.csv")
    by_desc = {f["description"]: f["fdc_id"] for f in foods}

    wanted: dict[str, tuple[str, str, str]] = {}
    for desc, short, cat, group in FOODS:
        fdc_id = by_desc.get(desc)
        if fdc_id is None:
            logger.warning("Food not found in SR Legacy, skipping: %s", desc)
            continue
        wanted[fdc_id] = (short, cat, group)

    values: dict[str, dict[str, float]] = {fid: {} for fid in wanted}
    for row in _read_csv(zf, "food_nutrient.csv"):
        fid = row["fdc_id"]
        if fid in wanted:
            nid = int(row["nutrient_id"])
            if nid in NUTRIENTS and row["amount"]:
                values[fid][NUTRIENTS[nid]] = float(row["amount"])

    rows = []
    long_rows = []
    for fid, (short, cat, group) in wanted.items():
        v = values[fid]
        protein = v.get("protein_g")
        if not protein or "lysine" not in v:
            logger.warning("No amino acid data for %s, skipping.", short)
            continue

        def per_g(*names: str) -> float:
            # g amino acid per 100 g food -> mg amino acid per g protein
            return round(sum(v.get(n, 0.0) for n in names) * 1000 / protein, 1)

        aa = {
            "histidine": per_g("histidine"), "isoleucine": per_g("isoleucine"),
            "leucine": per_g("leucine"), "lysine": per_g("lysine"),
            "sulfur_amino_acids": per_g("methionine", "cystine"),
            "aromatic_amino_acids": per_g("phenylalanine", "tyrosine"),
            "threonine": per_g("threonine"), "tryptophan": per_g("tryptophan"),
            "valine": per_g("valine"),
        }
        ratios = {k: aa[k] / REFERENCE_PATTERN[k] for k in aa}
        limiting = min(ratios, key=ratios.get)

        rows.append({
            "food": short,
            "category": cat,
            "food_group": group,
            "protein_g_per_100g": round(protein, 2),
            "energy_kcal_per_100g": v.get("energy_kcal"),
            "fat_g_per_100g": v.get("fat_g"),
            "carbohydrate_g_per_100g": v.get("carbohydrate_g"),
            "fiber_g_per_100g": v.get("fiber_g"),
            **{f"{k}_mg_per_g_protein": val for k, val in aa.items()},
            "amino_acid_score": round(ratios[limiting], 2),
            "limiting_amino_acid": limiting,
            "usda_fdc_id": int(fid),
        })
        for k, val in aa.items():
            long_rows.append({
                "food": short, "category": cat, "food_group": group,
                "amino_acid": k, "mg_per_g_protein": val,
                "reference_mg_per_g_protein": REFERENCE_PATTERN[k],
                "ratio_to_reference": round(ratios[k], 2),
            })

    ref = pd.DataFrame(
        [{"amino_acid": k, "reference_mg_per_g_protein": val,
          "source": "FAO/WHO/UNU 2007, WHO TRS 935, adult pattern"} for k, val in REFERENCE_PATTERN.items()]
    )
    foods_df = pd.DataFrame(rows).sort_values(["category", "food_group", "food"]).reset_index(drop=True)
    return {"foods": foods_df, "amino_acid_profile": pd.DataFrame(long_rows), "reference_pattern": ref}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the plant vs animal protein dataset from USDA FDC")
    parser.add_argument("--out", default=str(Path(settings.excel_dir) / "protein_sources.xlsx"))
    parser.add_argument("--zip", default=None, help="Local path to the SR Legacy CSV zip (skips download)")
    args = parser.parse_args()

    if args.zip:
        data = Path(args.zip).read_bytes()
    else:
        logger.info("Downloading USDA SR Legacy (about 6 MB)...")
        data = httpx.get(SR_LEGACY_ZIP, timeout=120, follow_redirects=True).raise_for_status().content

    sheets = build_dataset(data)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
    logger.info("Wrote %s (%d foods)", out, len(sheets["foods"]))


if __name__ == "__main__":
    main()

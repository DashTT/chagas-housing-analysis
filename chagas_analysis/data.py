"""Read only the questionnaire fields needed for modeling."""

import csv
import hashlib
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

import pandas as pd


TARGET_COLUMN = "Status entomologico"
BOOLEAN_FEATURES = {
    "A5 Escusado de uso exclusivo del hogar": "private_toilet",
    "B1 Losa de hormigón": "roof_concrete",
    "B1 Asbestos o similares": "roof_asbestos",
    "B1 Zinc": "roof_zinc",
    "B1 Teja": "roof_tile",
    "B1 Paja palma o similares": "roof_thatch",
    "B1 Otros materiales": "roof_other",
    "B2 Hormigón ladrillo o bloque": "wall_concrete_or_brick",
    "B2 Adobe o tapia": "wall_adobe",
    "B2 Madera": "wall_wood",
    "B2 Caña guadua revestida con papel": "wall_bamboo_paper",
    "B2 Caña guadua revestida o rellena de barro": "wall_bamboo_mud",
    "B2 Caña guadua no revestida": "wall_bamboo_uncovered",
    "B3 Entablado rústico": "floor_rough_wood",
    "B3 Parquet": "floor_parquet",
    "B3 Baldosa o vinyl": "floor_tile_or_vinyl",
    "B3 Ladrillo o cemento": "floor_brick_or_cement",
    "B3 Caña guadua": "floor_bamboo",
    "B3 Tierra": "floor_earth",
    "B3 Otros materiales": "floor_other",
}

# Preserve the questionnaire codes used in the original study. English feature
# names describe the resulting indicator, rather than renaming raw columns.
CODE_FEATURES = {
    "E2. Donde": ("chicken_pen_codes_1_to_3", {1, 2, 3}, set(range(6))),
    "E6. Donde": ("guinea_pig_pen_codes_1_to_3", {1, 2, 3}, set(range(7))),
    "E9. Donde": ("goat_sheep_pen_codes_1_to_3", {1, 2, 3}, set(range(6))),
    "F1. Ratones": ("frequent_mice", {3, 4}, set(range(5))),
    "F2. Ratas": ("frequent_rats", {3, 4}, set(range(5))),
    "H1. Hojas de Palma de coco": ("stored_coconut_leaves", {1}, {0, 1, 2}),
    "H2. Hojas de Palma de Cade o tagua": ("stored_tagua_leaves", {1}, {0, 1, 2}),
    "H3. Hojas de Palmera (Otro Tipo)": ("stored_other_palm_leaves", {1}, {0, 1, 2}),
    "H4. Desperdicios de la cosecha": ("stored_crop_waste", {1}, {0, 1, 2}),
    "H5. Productos agricolas de la cosecha": ("stored_crop_products", {1}, {0, 1, 2}),
    "I1. Piñuelas": ("nearby_bromeliads", {1}, {0, 1, 2}),
    "I2. Arbustos": ("nearby_shrubs", {1}, {0, 1, 2}),
    "I3. Arboles frutales": ("nearby_fruit_trees", {1}, {0, 1, 2}),
    "I4. Maleza o monte": ("nearby_brush", {1}, {0, 1, 2}),
    "J2. Palmas de coco": ("nearby_coconut_palms", {1}, {0, 1, 2}),
    "J3. Palmas de cade o tagua": ("nearby_tagua_palms", {1}, {0, 1, 2}),
    "J4. Palma Africana": ("nearby_african_palms", {1}, {0, 1, 2}),
    "J5. Otro tipo de de palmera o palma": ("nearby_other_palms", {1}, {0, 1, 2}),
}
REQUIRED_COLUMNS = {*BOOLEAN_FEATURES, *CODE_FEATURES, TARGET_COLUMN}
SCHEMA_VERSION = 1


@dataclass
class PreparedData:
    features: pd.DataFrame
    target: pd.Series
    quality: dict
    source_sha256: str | None = None
    local_file_modified_utc: str | None = None


def require_local_path(path: Path) -> None:
    """Reject network paths before opening a file or probing its metadata."""
    text = str(path).replace("\\", "/")
    if text.startswith("//") or re.match(r"^[A-Za-z][A-Za-z0-9+.-]+:", text):
        raise ValueError("Use a local file path. UNC paths and URLs are not supported.")


def validate_columns(columns) -> None:
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate questionnaire fields in the header.")
    missing = REQUIRED_COLUMNS.difference(columns)
    if missing:
        raise ValueError("Missing questionnaire fields: " + ", ".join(sorted(missing)))


def clean_values(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().replace("", pd.NA)


def prepare_data(raw: pd.DataFrame) -> PreparedData:
    """Validate the selected fields and build 38 binary features."""
    validate_columns(raw.columns)
    features = pd.DataFrame(index=raw.index)
    invalid_counts = {}
    missing_counts = {}

    for source, name in BOOLEAN_FEATURES.items():
        values = clean_values(raw[source])
        encoded = values.str.upper().map({
            "VERDADERO": 1,
            "FALSO": 0,
        })
        features[name] = encoded
        invalid_counts[name] = int((values.notna() & encoded.isna()).sum())
        missing_counts[name] = int(values.isna().sum())

    for source, (name, positive, allowed) in CODE_FEATURES.items():
        values = clean_values(raw[source])
        numeric = pd.to_numeric(values, errors="coerce")
        valid = numeric.isin(allowed)
        features[name] = numeric.isin(positive).astype(int).where(valid)
        invalid_counts[name] = int((values.notna() & ~valid).sum())
        missing_counts[name] = int(values.isna().sum())

    labels = clean_values(raw[TARGET_COLUMN])
    target = labels.str.lower().map({
        "negativa": 0,
        "positiva": 1,
    })
    invalid_or_missing = target.isna()
    eligible = features.notna().all(axis=1) & ~invalid_or_missing
    features = features.loc[eligible].astype("uint8").reset_index(drop=True)
    target = target.loc[eligible].astype(int).reset_index(drop=True)
    quality = {
        "source_rows": len(raw),
        "feature_count": len(features.columns),
        "included_rows": len(features),
        "excluded_rows": int((~eligible).sum()),
        "positive_rows": int(target.sum()),
        "missing_feature_values": {
            key: value for key, value in missing_counts.items() if value
        },
        "invalid_feature_values": {
            key: value for key, value in invalid_counts.items() if value
        },
        "missing_target_rows": int(labels.isna().sum()),
        "invalid_target_rows": int((labels.notna() & invalid_or_missing).sum()),
        "unrecognized_or_missing_target_rows": int(invalid_or_missing.sum()),
    }
    return PreparedData(features, target, quality)


def load_questionnaire(path: Path) -> PreparedData:
    """Check the original header and row widths before keeping only study fields."""
    require_local_path(path)
    try:
        with path.open("rb") as source:
            local = os.fstat(source.fileno())
            snapshot = source.read()
            if (len(snapshot) != local.st_size
                    or os.fstat(source.fileno()).st_mtime_ns != local.st_mtime_ns):
                raise ValueError("The local questionnaire CSV changed during the read.")
        digest = hashlib.sha256(snapshot).hexdigest()
        with StringIO(snapshot.decode("utf-8-sig"), newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, None)
            if not header:
                raise ValueError("The questionnaire CSV has no header.")
            validate_columns(header)
            # A wide row can silently shift columns with pandas' CSV index inference.
            positions = [i for i, name in enumerate(header) if name in REQUIRED_COLUMNS]
            rows = []
            for row in reader:
                if len(row) != len(header):
                    raise ValueError("Questionnaire row width does not match the header.")
                rows.append([row[i] for i in positions])
    except FileNotFoundError:
        raise ValueError("Local questionnaire CSV not found.") from None
    except OSError:
        raise ValueError("Cannot read the local questionnaire CSV.") from None
    except (UnicodeDecodeError, csv.Error):
        raise ValueError("Expected a well-formed UTF-8 questionnaire CSV.") from None

    raw = pd.DataFrame(rows, columns=[header[i] for i in positions])
    prepared = prepare_data(raw)
    prepared.source_sha256 = digest
    prepared.local_file_modified_utc = datetime.fromtimestamp(local.st_mtime, UTC).isoformat()
    return prepared

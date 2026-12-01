"""Dataset spec, schema inference, and loading of the source table.

Owner: person A. Nothing here hard-codes UCI Zoo. A dataset is described by a small
JSON spec (configs/datasets/*.json). The attribute schema is inferred from the data,
with optional per-column overrides. Profiles and names are built in profiles.py, and
games in manifests.py.

Attribute types:
    boolean      values 0/1, true/false, or yes/no. Predicates: eq true or false.
    numeric      integers or floats. Predicates: eq/gt/ge/lt/le with a threshold.
    categorical  anything else (strings). Predicates: eq one observed value.

Likelihoods are deterministic: an object either satisfies a predicate or it does not.
Beliefs therefore stay uniform over the surviving set, and H = log2(surviving count).
"""

import csv
import hashlib
import io
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MANIFEST_VERSION = "0.2"
BOOL_TOKENS = {
    "0": 0,
    "1": 1,
    "false": 0,
    "true": 1,
    "no": 0,
    "yes": 1,
    "f": 0,
    "t": 1,
    "n": 0,
    "y": 1,
}
ATTRIBUTE_TYPES = ("boolean", "numeric", "categorical")
OPS_BY_TYPE = {
    "boolean": ("eq",),
    "categorical": ("eq",),
    "numeric": ("eq", "gt", "ge", "lt", "le"),
}
NAME_VARIANTS = ("named", "anonymous")

type Value = int | float | str
type Manifests = dict[str, Any]
type Audit = dict[str, Any]

# Schema


@dataclass(frozen=True)
class Attribute:
    """One question-able column. Booleans are stored as 0/1 in the domain."""

    name: str
    type: str
    domain: tuple[Value, ...]
    definition: str
    thresholds: tuple[Value, ...] = ()

    @property
    def ops(self) -> tuple[str, ...]:
        return OPS_BY_TYPE[self.type]


@dataclass(frozen=True)
class Schema:
    """Ordered attributes of one dataset."""

    dataset_name: str
    attributes: tuple[Attribute, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.attributes)

    def __getitem__(self, name: str) -> Attribute:
        for attribute in self.attributes:
            if attribute.name == name:
                return attribute
        raise KeyError(name)

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def to_dict(self) -> dict[str, Any]:
        """JSON description, used in manifests and in the parser prompt."""
        return {
            "dataset_name": self.dataset_name,
            "attributes": [
                {
                    **asdict(a),
                    "ops": list(a.ops),
                    "domain": list(a.domain),
                    "thresholds": list(a.thresholds),
                }
                for a in self.attributes
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Schema":
        return cls(
            data["dataset_name"],
            tuple(
                Attribute(
                    a["name"],
                    a["type"],
                    tuple(a["domain"]),
                    a["definition"],
                    tuple(a["thresholds"]),
                )
                for a in data["attributes"]
            ),
        )

    @property
    def version(self) -> str:
        """Content hash. It changes whenever attributes, domains, thresholds, or definitions do."""
        digest = hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()
        return "s-" + digest[:10]


# Loading


@dataclass(frozen=True)
class Row:
    """One source row. row_id "r001" is the first data row of the file."""

    row_id: str
    name: str
    values: tuple[Value, ...]
    extra: dict[str, str] = field(default_factory=dict, hash=False, compare=False)


def load_spec(path: Path) -> dict[str, Any]:
    """Read a dataset spec and fill the documented defaults explicitly."""
    spec: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    spec.setdefault("header", True)
    spec.setdefault("delimiter", ",")
    spec.setdefault("exclude_columns", [])
    spec.setdefault("attributes", {})
    spec.setdefault("numeric_thresholds", "integer_range")
    spec.setdefault("flag_names", [])
    for required in ("name", "source", "name_column"):
        if required not in spec:
            raise ValueError(f"Dataset spec is missing {required!r}.")
    return spec


def _infer_type(raw: list[str]) -> str:
    """0/1 or yes/no columns are boolean, all-number columns numeric, the rest categorical.

    A numeric column that only ever holds 0 and 1 becomes boolean. Override it in the
    spec if that is unwanted.
    """
    low = {v.strip().lower() for v in raw}
    if low <= {"0", "1"} or low <= {"true", "false", "yes", "no", "t", "f", "y", "n"}:
        return "boolean"
    try:
        [float(v) for v in raw]
    except ValueError:
        return "categorical"
    return "numeric"


def _convert(value: str, kind: str) -> Value:
    value = value.strip()
    if kind == "boolean":
        return BOOL_TOKENS[value.lower()]
    if kind == "numeric":
        number = float(value)
        return int(number) if number.is_integer() else number
    return value


def load_dataset(spec: dict[str, Any], root: Path) -> tuple[list[Row], Schema, str]:
    """Read the source table and infer the schema.

    Returns:
        The rows, the schema, and the SHA-256 of the source file.
    """
    source = root / spec["source"]
    text = source.read_text(encoding="utf-8")
    reader = csv.reader(io.StringIO(text), delimiter=spec["delimiter"])
    table = [[c.strip() for c in r] for r in reader if r and any(c.strip() for c in r)]
    if spec["header"]:
        columns, table = table[0], table[1:]
    else:
        columns = list(spec.get("columns") or [])
        if not columns:
            raise ValueError("header: false requires a 'columns' list in the spec.")
    if len(set(columns)) != len(columns):
        raise ValueError("Duplicate column names.")
    for index, row in enumerate(table, start=1):
        if len(row) != len(columns):
            raise ValueError(f"Row {index}: expected {len(columns)} fields, got {len(row)}.")
    name_column = spec["name_column"]
    if name_column not in columns:
        raise ValueError(f"name_column {name_column!r} is not a column.")
    excluded = set(spec["exclude_columns"]) | {name_column}
    attribute_columns = [c for c in columns if c not in excluded]
    if not attribute_columns:
        raise ValueError("No attribute columns are left after exclusions.")

    overrides: dict[str, dict[str, Any]] = spec["attributes"] or {}
    unknown = set(overrides) - set(attribute_columns)
    if unknown:
        raise ValueError(f"Overrides name unknown or excluded columns: {sorted(unknown)}.")
    index_of = {c: columns.index(c) for c in columns}
    attributes = []
    for column in attribute_columns:
        raw = [r[index_of[column]] for r in table]
        override = overrides.get(column) or {}
        kind = override.get("type") or _infer_type(raw)
        if kind not in ATTRIBUTE_TYPES:
            raise ValueError(f"{column}: unknown type {kind!r}.")
        try:
            values = [_convert(v, kind) for v in raw]
        except (KeyError, ValueError) as error:
            raise ValueError(f"Column {column!r} cannot be read as {kind}: {error}") from None
        domain: tuple[Value, ...] = (0, 1) if kind == "boolean" else tuple(sorted(set(values)))
        thresholds: tuple[Value, ...] = ()
        if kind == "numeric":
            if "thresholds" in override:
                thresholds = tuple(override["thresholds"])
            elif spec["numeric_thresholds"] == "integer_range" and all(
                isinstance(v, int) for v in domain
            ):
                thresholds = tuple(range(int(domain[0]), int(domain[-1]) + 1))
            else:
                thresholds = domain
        definition = override.get("definition") or column.replace("_", " ")
        attributes.append(Attribute(column, kind, domain, definition, thresholds))
    schema = Schema(spec["name"], tuple(attributes))

    rows = []
    for index, row in enumerate(table, start=1):
        values_in_order = tuple(_convert(row[index_of[a.name]], a.type) for a in attributes)
        extra = {c: row[index_of[c]] for c in spec["exclude_columns"]}
        rows.append(Row(f"r{index:03d}", row[index_of[name_column]], values_in_order, extra))
    return rows, schema, hashlib.sha256(source.read_bytes()).hexdigest()

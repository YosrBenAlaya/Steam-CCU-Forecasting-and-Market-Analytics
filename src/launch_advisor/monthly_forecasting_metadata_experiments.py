"""Controlled metadata comparison for monthly average-CCU forecasting."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.launch_advisor import monthly_forecasting_models as shared
from src.launch_advisor.data_preparation import GAMES_PATH, load_games
from src.launch_advisor.monthly_forecasting_features import FEATURE_CONFIGURATIONS
from src.launch_advisor.monthly_forecasting_production import EXTRA_TREES_PARAMETERS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "monthly_forecasting_training_v1.csv"
)
REPORT_DIR = PROJECT_ROOT / "reports" / "monthly_forecasting_metadata_experiments"

BASELINE_FEATURES = tuple(
    FEATURE_CONFIGURATIONS["core_prediction_seasonality"]
)
TARGET_COLUMN = "target_avg_players"
RANDOM_STATE = 42

CONFIGURATIONS = (
    "baseline",
    "genres",
    "price_f2p",
    "categories",
    "genres_price_f2p_categories",
    "all_useful_metadata",
    "release_date_game_age",
)

CONFIGURATION_METADATA_FIELDS = {
    "baseline": (),
    "genres": ("Genres",),
    "price_f2p": ("Price", "free_to_play"),
    "categories": ("Categories",),
    "genres_price_f2p_categories": (
        "Genres",
        "Categories",
        "Price",
        "free_to_play",
    ),
    "all_useful_metadata": (
        "Genres",
        "Categories",
        "Price",
        "free_to_play",
        "Windows",
        "Mac",
        "Linux",
        "Required age",
    ),
    "release_date_game_age": ("game_age_months",),
}

METADATA_CONFIGURATIONS = CONFIGURATIONS[1:]
EXPERIMENT_ROW_ID = "_experiment_row_id"
MIN_SHARED_VALIDATION_ROWS = 100
MIN_SHARED_VALIDATION_GAMES = 30


@dataclass(frozen=True)
class MetadataAuditResult:
    dataset: pd.DataFrame
    audit: pd.DataFrame
    game_and_row_counts: pd.DataFrame


def parse_multilabel(value: object) -> Tuple[str, ...]:
    """Parse a comma-separated label field without inventing missing labels."""
    if value is None or pd.isna(value):
        return ()
    text = str(value).strip()
    if not text or text in ("[]", "{}"):
        return ()
    return tuple(
        label
        for label in (
            item.strip().strip("[]").strip("'\" ")
            for item in text.split(",")
        )
        if label
    )


def parse_release_month(value: object) -> Optional[pd.Period]:
    """Parse Dataset 1 release text into a month."""
    if value is None or pd.isna(value):
        return None
    parsed = pd.to_datetime(
        str(value).strip(),
        format="%b %d, %Y",
        errors="coerce",
    )
    if pd.isna(parsed):
        return None
    return parsed.to_period("M")


def chronological_split(data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Reuse the existing target-month boundaries without old row counts."""
    input_months = shared._parse_months(data["input_month"])
    target_months = shared._parse_months(data["target_month"])
    if input_months.isna().any() or target_months.isna().any():
        raise ValueError("Input and target months must be valid YYYY-MM values.")
    if not target_months.eq(input_months + 1).all():
        raise ValueError(
            "Every target month must be exactly one calendar month after input."
        )
    training_end = pd.Period("2023-09", freq="M")
    validation_start = pd.Period("2023-10", freq="M")
    validation_end = pd.Period("2024-09", freq="M")
    test_start = pd.Period("2024-10", freq="M")
    test_end = pd.Period("2025-09", freq="M")
    masks = {
        "training": target_months.le(training_end),
        "validation": (
            target_months.ge(validation_start)
            & target_months.le(validation_end)
        ),
        "test": target_months.ge(test_start) & target_months.le(test_end),
    }
    if not (masks["training"] | masks["validation"] | masks["test"]).all():
        raise ValueError(
            "Some target months are outside the configured boundaries."
        )
    return {
        name: data.loc[mask].copy().reset_index(drop=True)
        for name, mask in masks.items()
    }


def join_metadata(
    training_data: pd.DataFrame,
    games: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Join historical training rows to Games.csv by numeric AppID."""
    if "AppID" not in training_data or "AppID" not in (
        games.columns if games is not None else load_games().columns
    ):
        raise ValueError("AppID is required for metadata matching.")

    source = games if games is not None else load_games()
    game_ids = pd.to_numeric(source["AppID"], errors="coerce")
    source = source.copy()
    source["_appid"] = game_ids
    valid_ids = source["_appid"].notna() & source["_appid"].mod(1).eq(0)
    source = source.loc[valid_ids].copy()
    source["_appid"] = source["_appid"].astype("int64")
    duplicate_ids = source["_appid"].duplicated(keep=False)
    source = source.loc[~duplicate_ids].copy()

    candidate_columns = [
        "Price",
        "Genres",
        "Categories",
        "Tags",
        "Release date",
        "Windows",
        "Mac",
        "Linux",
        "Required age",
    ]
    data = training_data.drop(
        columns=[column for column in candidate_columns if column in training_data],
        errors="ignore",
    ).copy()
    data["_appid"] = pd.to_numeric(data["AppID"], errors="coerce")
    data["_appid"] = data["_appid"].where(
        data["_appid"].notna() & data["_appid"].mod(1).eq(0)
    )

    available = ["_appid"] + [
        column for column in candidate_columns if column in source.columns
    ]
    joined = data.merge(
        source.loc[:, available].rename(columns={"_appid": "AppID_join"}),
        left_on="_appid",
        right_on="AppID_join",
        how="left",
        validate="many_to_one",
    )
    joined["metadata_match"] = joined["AppID_join"].notna()

    for field in ("Price", "Genres", "Categories", "Tags", "Release date",
                  "Windows", "Mac", "Linux", "Required age"):
        if field not in joined:
            joined[field] = np.nan

    joined["Price"] = pd.to_numeric(joined["Price"], errors="coerce")
    joined["free_to_play"] = joined["Price"].eq(0).where(
        joined["Price"].notna()
    )
    for platform in ("Windows", "Mac", "Linux"):
        if platform in joined:
            joined[platform] = pd.to_numeric(
                joined[platform].map(
                    lambda value: (
                        1.0
                        if isinstance(value, (bool, np.bool_)) and value
                        else (
                            1.0
                            if str(value).strip().lower() in ("true", "1")
                            else (
                                0.0
                                if str(value).strip().lower() in ("false", "0")
                                else np.nan
                            )
                        )
                    )
                ),
                errors="coerce",
            )
    joined["Required age"] = pd.to_numeric(
        joined["Required age"],
        errors="coerce",
    )

    release_periods = joined["Release date"].map(parse_release_month)
    if "input_month" in joined:
        input_periods = shared._parse_months(joined["input_month"])
        joined["game_age_months"] = (
            (input_periods.dt.year - release_periods.map(
                lambda value: value.year if value is not None else np.nan
            )) * 12
            + input_periods.dt.month
            - release_periods.map(
                lambda value: value.month if value is not None else np.nan
            )
        ).where(input_periods.notna() & release_periods.map(
            lambda value: value is not None
        ))
    else:
        joined["game_age_months"] = np.nan
    return joined


def audit_metadata(
    joined: pd.DataFrame,
    games: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Report compact metadata availability and quality statistics."""
    fields = (
        "Price",
        "Genres",
        "Categories",
        "Tags",
        "Release date",
        "Windows",
        "Mac",
        "Linux",
        "free_to_play",
        "Required age",
    )
    rows = []
    descriptions = {
        "Price": "numeric",
        "Genres": "multi-label",
        "Categories": "multi-label",
        "Tags": "multi-label",
        "Release date": "categorical date",
        "Windows": "numeric boolean",
        "Mac": "numeric boolean",
        "Linux": "numeric boolean",
        "free_to_play": "numeric boolean",
        "Required age": "numeric",
        "game_age_months": "numeric",
    }
    for field in fields:
        if field not in joined:
            continue
        values = joined[field]
        labels = None
        if field in ("Genres", "Categories", "Tags"):
            labels = set()
            for value in values.dropna():
                labels.update(parse_multilabel(value))
        rows.append({
            "field": field,
            "availability_percent": float(values.notna().mean() * 100),
            "missing_percent": float(values.isna().mean() * 100),
            "distinct_values": (
                len(labels)
                if labels is not None
                else int(values.nunique(dropna=True))
            ),
            "type": descriptions[field],
            "client_supplied_reliably": (
                "Yes"
                if field not in ("Tags",)
                else "No — user could provide but high-cardinality"
            ),
            "leakage_risk": (
                "Current snapshot; tags may change after launch"
                if field == "Tags"
                else (
                    "Current snapshot; price/platforms may change"
                    if field in ("Price", "free_to_play", "Windows", "Mac", "Linux")
                    else (
                        "Historical reconstruction not guaranteed"
                        if field == "Release date"
                        else "Low to moderate if snapshot is treated as launch-time"
                    )
                )
            ),
        })
    return pd.DataFrame(rows)


def configuration_coverage(
    data: pd.DataFrame,
    configuration: str,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Filter to rows whose metadata exists for this controlled comparison."""
    eligible = pd.Series(True, index=data.index, dtype=bool)
    if configuration in ("genres", "genres_price_f2p_categories", "all_useful_metadata"):
        eligible &= data["Genres"].notna()
    if configuration in (
        "price_f2p",
        "genres_price_f2p_categories",
        "all_useful_metadata",
    ):
        eligible &= data["Price"].notna()
    if configuration in (
        "categories",
        "genres_price_f2p_categories",
        "all_useful_metadata",
    ):
        eligible &= data["Categories"].notna()
    if configuration == "all_useful_metadata":
        eligible &= (
            data[["Windows", "Mac", "Linux", "Required age"]].notna().all(axis=1)
        )
    if configuration == "release_date_game_age":
        eligible &= data["game_age_months"].notna()
    return data.loc[eligible].copy().reset_index(drop=True), eligible


def label_feature_names(
    training: pd.DataFrame,
    field: str,
) -> Tuple[str, ...]:
    labels = set()
    for value in training[field].dropna():
        labels.update(parse_multilabel(value))
    return tuple(sorted(labels))


def add_metadata_features(
    data: pd.DataFrame,
    configuration: str,
    genre_labels: Tuple[str, ...] = (),
    category_labels: Tuple[str, ...] = (),
) -> pd.DataFrame:
    """Create flat numeric features for a controlled configuration."""
    result = data.loc[:, list(BASELINE_FEATURES)].copy()
    numeric_fields = []
    if configuration in (
        "price_f2p",
        "genres_price_f2p_categories",
        "all_useful_metadata",
    ):
        numeric_fields.extend(("Price", "free_to_play"))
    if configuration == "all_useful_metadata":
        numeric_fields.extend(("Windows", "Mac", "Linux", "Required age"))
    if configuration == "release_date_game_age":
        numeric_fields.append("game_age_months")
    for field in numeric_fields:
        result[field] = pd.to_numeric(data[field], errors="coerce")

    if configuration in (
        "genres",
        "genres_price_f2p_categories",
        "all_useful_metadata",
    ):
        result["Genres__missing"] = data["Genres"].isna().astype(float)
        for label in genre_labels:
            result[f"Genre={label}"] = data["Genres"].map(
                lambda value: float(label in parse_multilabel(value))
            )
    if configuration in (
        "categories",
        "genres_price_f2p_categories",
        "all_useful_metadata",
    ):
        result["Categories__missing"] = data["Categories"].isna().astype(float)
        for label in category_labels:
            result[f"Category={label}"] = data["Categories"].map(
                lambda value: float(label in parse_multilabel(value))
            )
    return result


def build_pipeline() -> Pipeline:
    """Build one fixed production-style Extra Trees pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("regressor", ExtraTreesRegressor(**EXTRA_TREES_PARAMETERS)),
    ])


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> Dict[str, float]:
    return shared.calculate_metrics(actual, predicted)


def _feature_labels(
    training: pd.DataFrame,
    configuration: str,
    include_metadata: bool,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    genre_labels = (
        label_feature_names(training, "Genres")
        if include_metadata
        and configuration in (
            "genres",
            "genres_price_f2p_categories",
            "all_useful_metadata",
        )
        else ()
    )
    category_labels = (
        label_feature_names(training, "Categories")
        if include_metadata
        and configuration in (
            "categories",
            "genres_price_f2p_categories",
            "all_useful_metadata",
        )
        else ()
    )
    return genre_labels, category_labels


def _transform_features(
    data: pd.DataFrame,
    configuration: str,
    include_metadata: bool,
    genre_labels: Tuple[str, ...],
    category_labels: Tuple[str, ...],
) -> pd.DataFrame:
    if include_metadata:
        return add_metadata_features(
            data,
            configuration,
            genre_labels,
            category_labels,
        )
    return data.loc[:, list(BASELINE_FEATURES)].copy()


def fit_validation_candidate(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    configuration: str,
    include_metadata: bool,
) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Fit once on training rows and return validation predictions."""
    genre_labels, category_labels = _feature_labels(
        training,
        configuration,
        include_metadata,
    )
    training_features = _transform_features(
        training,
        configuration,
        include_metadata,
        genre_labels,
        category_labels,
    )
    validation_features = _transform_features(
        validation,
        configuration,
        include_metadata,
        genre_labels,
        category_labels,
    )
    training_targets = shared._target_values(training)
    validation_targets = shared._target_values(validation)

    pipeline = build_pipeline()
    pipeline.fit(training_features, np.log1p(training_targets))
    training_prediction = np.maximum(
        np.expm1(pipeline.predict(training_features)),
        0.0,
    )
    validation_prediction = np.maximum(
        np.expm1(pipeline.predict(validation_features)),
        0.0,
    )

    train_metrics = calculate_metrics(
        training_targets,
        training_prediction,
    )
    validation_metrics = calculate_metrics(
        validation_targets,
        validation_prediction,
    )
    group_rows = shared.group_metrics(
        validation_targets,
        validation_prediction,
        "metadata" if include_metadata else "baseline",
        "Extra Trees",
        "Validation",
    )
    for row in group_rows:
        row["configuration"] = configuration
        row["variant"] = "metadata" if include_metadata else "baseline"
    for row in group_rows:
        row["evaluation_cohort"] = "configuration_eligible_validation"

    prediction_frame = validation.loc[
        :, [EXPERIMENT_ROW_ID, "AppID", "target_month"]
    ].copy()
    prediction_frame["actual_target"] = validation_targets
    prediction_frame["predicted_target"] = validation_prediction
    prediction_frame["configuration"] = configuration
    prediction_frame["variant"] = (
        "metadata" if include_metadata else "baseline"
    )

    return (
        {
            "configuration": configuration,
            "variant": "metadata" if include_metadata else "baseline",
            "train_mae": train_metrics["mae"],
            "validation_mae": validation_metrics["mae"],
            "validation_rmse": validation_metrics["rmse"],
            "validation_r2": validation_metrics["r2"],
            "validation_median_absolute_error": (
                validation_metrics["median_absolute_error"]
            ),
            "training_row_count": len(training),
            "training_game_count": int(training["AppID"].nunique()),
            "validation_row_count": len(validation),
            "validation_game_count": int(validation["AppID"].nunique()),
        },
        pd.DataFrame(group_rows),
        prediction_frame,
    )


def build_shared_validation_comparison(
    validation_predictions: pd.DataFrame,
    coverage: pd.DataFrame,
    min_rows: int = MIN_SHARED_VALIDATION_ROWS,
    min_games: int = MIN_SHARED_VALIDATION_GAMES,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare every metadata candidate and baseline on one common cohort."""
    metadata_rows = validation_predictions.loc[
        validation_predictions["variant"].eq("metadata")
    ]
    row_id_sets = []
    for configuration in METADATA_CONFIGURATIONS:
        candidate = metadata_rows.loc[
            metadata_rows["configuration"].eq(configuration)
        ]
        if candidate.empty:
            raise ValueError(
                f"Validation predictions are missing metadata configuration "
                f"{configuration!r}."
            )
        if candidate[EXPERIMENT_ROW_ID].duplicated().any():
            raise ValueError(
                f"Duplicate validation row IDs for {configuration!r}."
            )
        row_id_sets.append(set(candidate[EXPERIMENT_ROW_ID]))

    common_row_ids = set.intersection(*row_id_sets)
    common_metadata = metadata_rows.loc[
        metadata_rows[EXPERIMENT_ROW_ID].isin(common_row_ids)
    ]
    common_games = int(common_metadata["AppID"].nunique())
    common_rows = len(common_row_ids)
    if common_rows < min_rows or common_games < min_games:
        raise ValueError(
            "Shared metadata validation cohort is too small: "
            f"{common_rows} rows across {common_games} games; requires at "
            f"least {min_rows} rows and {min_games} games."
        )

    full_validation_rows = int(
        coverage.loc[
            coverage["configuration"].eq("baseline"),
            "validation_rows",
        ].iloc[0]
    )
    full_validation_games = int(
        coverage.loc[
            coverage["configuration"].eq("baseline"),
            "validation_games",
        ].iloc[0]
    )
    coverage_by_configuration = coverage.set_index("configuration")
    comparison_rows = []
    shared_group_rows = []

    for configuration in METADATA_CONFIGURATIONS:
        candidate_rows = validation_predictions.loc[
            validation_predictions["configuration"].eq(configuration)
            & validation_predictions["variant"].eq("metadata")
            & validation_predictions[EXPERIMENT_ROW_ID].isin(common_row_ids)
        ]
        baseline_rows = validation_predictions.loc[
            validation_predictions["configuration"].eq(configuration)
            & validation_predictions["variant"].eq("baseline")
            & validation_predictions[EXPERIMENT_ROW_ID].isin(common_row_ids)
        ]
        candidate_rows = candidate_rows.sort_values(EXPERIMENT_ROW_ID)
        baseline_rows = baseline_rows.sort_values(EXPERIMENT_ROW_ID)
        candidate_ids = candidate_rows[EXPERIMENT_ROW_ID].tolist()
        baseline_ids = baseline_rows[EXPERIMENT_ROW_ID].tolist()
        if candidate_ids != baseline_ids:
            raise ValueError(
                f"Baseline and metadata validation rows differ for "
                f"{configuration!r}."
            )

        actual = candidate_rows["actual_target"].to_numpy(dtype=float)
        baseline_metrics = calculate_metrics(
            actual,
            baseline_rows["predicted_target"].to_numpy(dtype=float),
        )
        metadata_metrics = calculate_metrics(
            actual,
            candidate_rows["predicted_target"].to_numpy(dtype=float),
        )
        absolute_improvement = (
            baseline_metrics["mae"] - metadata_metrics["mae"]
        )
        percent_improvement = (
            absolute_improvement / baseline_metrics["mae"] * 100
            if baseline_metrics["mae"] > 0
            else np.nan
        )
        config_coverage = coverage_by_configuration.loc[configuration]
        comparison_rows.append({
            "configuration": configuration,
            "baseline_validation_mae": baseline_metrics["mae"],
            "metadata_validation_mae": metadata_metrics["mae"],
            "absolute_mae_improvement": absolute_improvement,
            "percent_mae_improvement": percent_improvement,
            "shared_validation_row_count": common_rows,
            "shared_validation_game_count": common_games,
            "configuration_validation_row_count": int(
                config_coverage["validation_rows"]
            ),
            "configuration_validation_game_count": int(
                config_coverage["validation_games"]
            ),
            "metadata_validation_row_coverage_percent": (
                config_coverage["validation_rows"]
                / full_validation_rows
                * 100
                if full_validation_rows
                else np.nan
            ),
            "metadata_validation_game_coverage_percent": (
                config_coverage["validation_games"]
                / full_validation_games
                * 100
                if full_validation_games
                else np.nan
            ),
        })

        for variant, predictions in (
            ("baseline", baseline_rows),
            ("metadata", candidate_rows),
        ):
            group_metrics = shared.group_metrics(
                actual,
                predictions["predicted_target"].to_numpy(dtype=float),
                configuration,
                "Extra Trees",
                "Validation",
            )
            for row in group_metrics:
                row["configuration"] = configuration
                row["variant"] = variant
                row["evaluation_cohort"] = "shared_validation_selection"
            shared_group_rows.extend(group_metrics)

    shared_rows = common_metadata.drop_duplicates(EXPERIMENT_ROW_ID).copy()
    shared_rows = shared_rows.loc[
        :, [EXPERIMENT_ROW_ID, "AppID", "target_month"]
    ].sort_values(EXPERIMENT_ROW_ID)
    return (
        pd.DataFrame(comparison_rows),
        shared_rows,
        pd.DataFrame(shared_group_rows),
    )


def select_metadata_configuration(
    paired_comparison: pd.DataFrame,
) -> Tuple[str, str]:
    """Select by paired percentage gain, then gain and metadata coverage."""
    score_columns = (
        "percent_mae_improvement",
        "absolute_mae_improvement",
        "metadata_validation_row_coverage_percent",
        "metadata_validation_game_coverage_percent",
    )
    eligible = paired_comparison.replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna(subset=list(score_columns))
    if eligible.empty:
        raise ValueError(
            "No metadata candidate has finite paired validation metrics "
            "for selection."
        )
    winner = eligible.sort_values(
        list(score_columns),
        ascending=[False, False, False, False],
        kind="stable",
    ).iloc[0]
    reason = (
        f"Selected {winner['configuration']} by paired validation percentage "
        f"MAE improvement ({winner['percent_mae_improvement']:.3f}%), "
        f"then absolute improvement and metadata row/game coverage, using "
        f"{int(winner['shared_validation_row_count'])} shared rows across "
        f"{int(winner['shared_validation_game_count'])} games."
    )
    return str(winner["configuration"]), reason


def validate_shared_validation_cohort(
    joined: pd.DataFrame,
    min_rows: int = MIN_SHARED_VALIDATION_ROWS,
    min_games: int = MIN_SHARED_VALIDATION_GAMES,
) -> Tuple[set, int, int]:
    """Check the shared cohort before fitting any candidate models."""
    row_id_sets = []
    for configuration in METADATA_CONFIGURATIONS:
        eligible, _ = configuration_coverage(joined, configuration)
        validation = chronological_split(eligible)["validation"]
        row_id_sets.append(set(validation[EXPERIMENT_ROW_ID]))

    common_row_ids = set.intersection(*row_id_sets)
    validation = chronological_split(joined)["validation"]
    common = validation.loc[
        validation[EXPERIMENT_ROW_ID].isin(common_row_ids)
    ]
    row_count = len(common_row_ids)
    game_count = int(common["AppID"].nunique())
    if row_count < min_rows or game_count < min_games:
        raise ValueError(
            "Shared metadata validation cohort is too small: "
            f"{row_count} rows across {game_count} games; requires at "
            f"least {min_rows} rows and {min_games} games. No models were fit."
        )
    return common_row_ids, row_count, game_count


def fit_final_candidate(
    training_validation: pd.DataFrame,
    test: pd.DataFrame,
    configuration: str,
    include_metadata: bool,
) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Refit one selected candidate on train+validation and evaluate test."""
    genre_labels, category_labels = _feature_labels(
        training_validation,
        configuration,
        include_metadata,
    )
    training_features = _transform_features(
        training_validation,
        configuration,
        include_metadata,
        genre_labels,
        category_labels,
    )
    test_features = _transform_features(
        test,
        configuration,
        include_metadata,
        genre_labels,
        category_labels,
    )
    training_targets = shared._target_values(training_validation)
    test_targets = shared._target_values(test)

    pipeline = build_pipeline()
    pipeline.fit(training_features, np.log1p(training_targets))
    test_prediction = np.maximum(
        np.expm1(pipeline.predict(test_features)),
        0.0,
    )
    metrics = calculate_metrics(test_targets, test_prediction)
    variant = "metadata" if include_metadata else "baseline"
    group_rows = shared.group_metrics(
        test_targets,
        test_prediction,
        configuration,
        "Extra Trees",
        "Test",
    )
    for row in group_rows:
        row["configuration"] = configuration
        row["variant"] = variant
        row["evaluation_cohort"] = "untouched_test"

    prediction_frame = test.loc[
        :, ["AppID", "target_month"]
    ].copy()
    prediction_frame["actual_target"] = test_targets
    prediction_frame["predicted_target"] = test_prediction
    prediction_frame["configuration"] = configuration
    prediction_frame["variant"] = variant
    return (
        {
            "configuration": configuration,
            "variant": variant,
            "test_mae": metrics["mae"],
            "test_rmse": metrics["rmse"],
            "test_r2": metrics["r2"],
            "test_median_absolute_error": metrics["median_absolute_error"],
        },
        pd.DataFrame(group_rows),
        prediction_frame,
    )


def markdown_table(data: pd.DataFrame) -> str:
    return shared._markdown_table(data)


def run_metadata_experiments(
    dataset_path: Optional[Union[str, Path]] = None,
    games_path: Optional[Union[str, Path]] = None,
    report_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, pd.DataFrame]:
    """Run all metadata comparisons using locked validation and test boundaries."""
    source_path = Path(dataset_path) if dataset_path else DATASET_PATH
    destination = Path(report_dir) if report_dir else REPORT_DIR
    if destination.exists():
        raise FileExistsError(
            f"Report destination already exists: {destination}"
        )

    training_data = pd.read_csv(source_path)
    games = load_games(games_path) if games_path else load_games(GAMES_PATH)
    joined = join_metadata(training_data, games)
    joined[EXPERIMENT_ROW_ID] = np.arange(len(joined), dtype=np.int64)
    audit = audit_metadata(joined)
    shared_row_ids, shared_row_count, shared_game_count = (
        validate_shared_validation_cohort(joined)
    )

    config_rows = []
    coverage_rows = []
    group_rows = []
    validation_prediction_frames = []
    split_rows = []

    for configuration in CONFIGURATIONS:
        eligible, _ = configuration_coverage(joined, configuration)
        if configuration == "baseline":
            eligible = joined.copy()
        splits = chronological_split(eligible)

        row_counts = {
            name: len(split)
            for name, split in splits.items()
        }
        coverage_rows.append({
            "configuration": configuration,
            "eligible_row_count": len(eligible),
            "eligible_game_count": int(eligible["AppID"].nunique()),
            "dropped_row_count": int(len(joined) - len(eligible)),
            "dropped_game_count": int(
                len(set(joined["AppID"]) - set(eligible["AppID"]))
            ),
            "metadata_fields": "; ".join(
                CONFIGURATION_METADATA_FIELDS[configuration]
            ) or "None",
            "training_rows": row_counts["training"],
            "validation_rows": row_counts["validation"],
            "validation_games": int(splits["validation"]["AppID"].nunique()),
            "test_rows": row_counts["test"],
        })
        for split_name, split in splits.items():
            split_rows.append({
                "configuration": configuration,
                "split": split_name,
                "target_month_start": {
                    "training": "",
                    "validation": "2023-10",
                    "test": "2024-10",
                }[split_name],
                "target_month_end": {
                    "training": "2023-09",
                    "validation": "2024-09",
                    "test": "2025-09",
                }[split_name],
                "actual_rows": len(split),
                "game_count": int(split["AppID"].nunique()),
            })

        for include_metadata in (False, True):
            if configuration == "baseline" and include_metadata:
                continue
            result, config_groups, validation_predictions = fit_validation_candidate(
                splits["training"],
                splits["validation"],
                configuration,
                include_metadata,
            )
            config_rows.append(result)
            group_rows.extend(
                config_groups.to_dict("records")
            )
            validation_prediction_frames.append(validation_predictions)

    comparison = pd.DataFrame(config_rows)
    comparison["absolute_mae_improvement"] = np.nan
    comparison["percent_mae_improvement"] = np.nan
    for configuration in CONFIGURATIONS:
        subset = comparison.loc[
            comparison["configuration"].eq(configuration)
        ]
        baseline_row = subset.loc[subset["variant"].eq("baseline")]
        metadata_row = subset.loc[subset["variant"].eq("metadata")]
        if baseline_row.empty or metadata_row.empty:
            continue
        baseline_mae = float(baseline_row.iloc[0]["validation_mae"])
        metadata_mae = float(metadata_row.iloc[0]["validation_mae"])
        improvement = baseline_mae - metadata_mae
        comparison.loc[
            comparison["configuration"].eq(configuration)
            & comparison["variant"].eq("metadata"),
            "absolute_mae_improvement",
        ] = improvement
        comparison.loc[
            comparison["configuration"].eq(configuration)
            & comparison["variant"].eq("metadata"),
            "percent_mae_improvement",
        ] = (
            improvement / baseline_mae * 100
            if baseline_mae != 0
            else np.nan
        )

    coverage = pd.DataFrame(coverage_rows)
    validation_predictions = pd.concat(
        validation_prediction_frames,
        ignore_index=True,
    )
    paired_comparison, shared_rows, shared_group_metrics = (
        build_shared_validation_comparison(
            validation_predictions,
            coverage,
        )
    )
    if set(shared_rows[EXPERIMENT_ROW_ID]) != shared_row_ids:
        raise ValueError(
            "Validation predictions did not preserve the prevalidated shared "
            "cohort."
        )
    selected_configuration, selection_reason = (
        select_metadata_configuration(paired_comparison)
    )
    paired_comparison["selected"] = paired_comparison[
        "configuration"
    ].eq(selected_configuration)
    selection = paired_comparison.loc[
        paired_comparison["selected"]
    ].copy()
    selection["selection_reason"] = selection_reason

    comparison["selected_for_final_test"] = (
        comparison["configuration"].eq(selected_configuration)
    )
    for metric in (
        "test_mae",
        "test_rmse",
        "test_r2",
        "test_median_absolute_error",
    ):
        comparison[metric] = np.nan

    selected_eligible, _ = configuration_coverage(
        joined,
        selected_configuration,
    )
    selected_splits = chronological_split(selected_eligible)
    training_validation = pd.concat(
        [
            selected_splits["training"],
            selected_splits["validation"],
        ],
        ignore_index=True,
    )
    test_prediction_frames = []
    for include_metadata in (False, True):
        final_result, final_groups, final_predictions = fit_final_candidate(
            training_validation,
            selected_splits["test"],
            selected_configuration,
            include_metadata,
        )
        result_mask = (
            comparison["configuration"].eq(selected_configuration)
            & comparison["variant"].eq(final_result["variant"])
        )
        for metric in (
            "test_mae",
            "test_rmse",
            "test_r2",
            "test_median_absolute_error",
        ):
            comparison.loc[result_mask, metric] = final_result[metric]
        group_rows.extend(final_groups.to_dict("records"))
        test_prediction_frames.append(final_predictions)

    group_rows.extend(shared_group_metrics.to_dict("records"))
    group_table = pd.DataFrame(group_rows)
    test_predictions = pd.concat(test_prediction_frames, ignore_index=True)
    split_audit = pd.DataFrame(split_rows)

    destination.mkdir(parents=True)
    tables = {
        "metadata_audit.csv": audit,
        "metadata_coverage.csv": coverage,
        "model_comparison.csv": comparison,
        "shared_validation_paired_comparison.csv": paired_comparison,
        "selection.csv": selection,
        "ccu_group_metrics.csv": group_table,
        "test_predictions.csv": test_predictions,
        "split_audit.csv": split_audit,
    }
    for filename, table in tables.items():
        table.to_csv(destination / filename, index=False)

    report = f"""# Controlled metadata experiments

## Method

The experiment compares the current nine prediction features against separately
joined Dataset 1 metadata. AppID is the only identifier used for joining.
All 13 candidate models are fit once on training rows and evaluated on
validation rows. Within each configuration, baseline and metadata candidates
use exactly the same eligible rows. Extra Trees uses the production parameters
and log1p targets, with inverse transformation and zero clipping.

Selection uses the intersection of validation rows eligible for all six
metadata configurations. The cohort contains {shared_row_count} rows across
{shared_game_count} games; at least {MIN_SHARED_VALIDATION_ROWS} rows and
{MIN_SHARED_VALIDATION_GAMES} games are required. Each metadata candidate is
compared with its matching baseline on those same rows. Candidates are ranked
by paired percentage MAE improvement, then absolute improvement, metadata row
coverage, and metadata game coverage. The existing 3.93/31.86 CCU group
boundaries are used for validation and test group metrics, with sample counts.

Only the selected metadata candidate and its matching baseline are refit on
training plus validation and evaluated on the untouched test set.

## Selection

{selection_reason}

{markdown_table(selection)}

## Shared-cohort paired validation comparison

{markdown_table(paired_comparison)}

## Metadata audit

{markdown_table(audit)}

## Coverage

{markdown_table(coverage)}

## Validation and test comparison

{markdown_table(comparison)}

## CCU group metrics and sample counts

{markdown_table(group_table)}

## Limitations

Metadata is from a current snapshot and may not represent values at historical
prediction dates. Tags are not included because they are high-cardinality,
changed over time, and not controlled in this experiment. Genres, categories,
platforms, price, and required age may still reflect post-launch or
unreliable current metadata. Release age is included only as a snapshot-derived
proxy and can not establish actual launch age.
"""
    (destination / "monthly_forecasting_metadata_experiments_report.md").write_text(
        report,
        encoding="utf-8",
    )
    return {
        "metadata_audit": audit,
        "metadata_coverage": coverage,
        "model_comparison": comparison,
        "shared_validation_paired_comparison": paired_comparison,
        "selection": selection,
        "ccu_group_metrics": group_table,
        "test_predictions": test_predictions,
        "split_audit": split_audit,
    }


if __name__ == "__main__":
    run_metadata_experiments()

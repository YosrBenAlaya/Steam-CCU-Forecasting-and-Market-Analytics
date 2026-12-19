"""FastAPI endpoints for monthly average-CCU predictions and game recommendations."""

from typing import Dict, List, Literal, Optional, Sequence, Union

from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import (
    BaseModel,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
)

from src.launch_advisor.analysis_service import get_analysis_summary
from src.launch_advisor.game_recommendations import (
    ComparisonPeriod,
    GameProfileInput,
    GameRecord,
    LookupStatus,
    MonthlyCcuPoint,
    get_recommendation_catalog,
    lookup_game,
    recommend_for_profile,
    recommend_similar_games,
)
from src.launch_advisor.monthly_forecasting_service import (
    predict_next_month_ccu,
)
from src.launch_advisor.overview_service import get_overview_summary


class MonthlyObservationRequest(BaseModel):
    month: StrictStr
    avg_players: Union[StrictInt, StrictFloat, None] = Field(...)


class PredictionRequest(BaseModel):
    game_name: StrictStr = Field(..., min_length=1)
    observations: List[MonthlyObservationRequest]


class GameSummaryResponse(BaseModel):
    app_id: int
    name: str
    genres: List[str]
    categories: List[str]
    tags: List[str]
    has_ccu_history: bool


class GameSearchResponse(BaseModel):
    status: LookupStatus
    query: str
    message: str
    game: Optional[GameSummaryResponse]
    candidates: List[GameSummaryResponse]


class MonthlyCcuPointResponse(BaseModel):
    month: str
    avg_players: float


class GameRecommendationItemResponse(BaseModel):
    app_id: int
    name: str
    genres: List[str]
    categories: List[str]
    tags: List[str]
    has_ccu_history: bool
    similarity_score: float
    shared_genres: List[str]
    shared_categories: List[str]
    shared_tags: List[str]
    explanation: str
    ccu_history: List[MonthlyCcuPointResponse]


class CcuComparisonSeriesResponse(BaseModel):
    app_id: int
    name: str
    role: Literal["selected", "recommended"]
    has_ccu_history: bool
    observed_months: int
    values: List[Optional[float]]


class CcuComparisonResponse(BaseModel):
    months: List[str]
    series: List[CcuComparisonSeriesResponse]


class GameRecommendationsResponse(BaseModel):
    selected_game: GameSummaryResponse
    recommendations: List[GameRecommendationItemResponse]
    selected_ccu_history: List[MonthlyCcuPointResponse]
    ccu_comparison: CcuComparisonResponse
    warnings: List[str]


class MetadataOptionsResponse(BaseModel):
    genres: List[str]
    categories: List[str]
    tags: List[str]


class GameProfileRecommendationRequest(BaseModel):
    game_name: Optional[StrictStr] = None
    launch_date: StrictStr = Field(..., min_length=1)
    price: Union[StrictInt, StrictFloat] = Field(..., ge=0)
    genres: List[StrictStr] = Field(default_factory=list)
    categories: List[StrictStr] = Field(default_factory=list)
    tags: List[StrictStr] = Field(default_factory=list)
    monthly_ccu: List[MonthlyObservationRequest] = Field(default_factory=list)
    comparison_period: ComparisonPeriod = "12m"


class GameProfileSummaryResponse(BaseModel):
    game_name: Optional[str]
    launch_date: str
    price: float
    genres: List[str]
    categories: List[str]
    tags: List[str]
    monthly_ccu: List[MonthlyCcuPointResponse]


class PriceComparisonResponse(BaseModel):
    input_price: float
    recommended_price: Optional[float]
    difference: Optional[float]
    direction: Literal["lower", "higher", "same", "unknown"]


class LaunchDateComparisonResponse(BaseModel):
    input_launch_date: str
    recommended_launch_date: Optional[str]
    difference_months: Optional[int]
    difference_days: Optional[int]
    relation: Literal["earlier", "later", "same", "unknown"]


class ProfileGameRecommendationItemResponse(BaseModel):
    app_id: int
    name: str
    release_date: Optional[str]
    price: Optional[float]
    genres: List[str]
    categories: List[str]
    tags: List[str]
    has_ccu_history: bool
    similarity_score: float
    shared_genres: List[str]
    shared_categories: List[str]
    shared_tags: List[str]
    missing_from_recommended_genres: List[str]
    missing_from_recommended_categories: List[str]
    missing_from_recommended_tags: List[str]
    extra_in_recommended_genres: List[str]
    extra_in_recommended_categories: List[str]
    extra_in_recommended_tags: List[str]
    price_comparison: PriceComparisonResponse
    launch_date_comparison: LaunchDateComparisonResponse
    explanation: str
    ccu_history: List[MonthlyCcuPointResponse]


class LifecycleCcuSeriesResponse(BaseModel):
    app_id: int
    name: str
    role: Literal["client", "recommended"]
    release_date: Optional[str]
    has_ccu_history: bool
    has_release_date: bool
    observed_months: int
    skipped_pre_launch_months: int
    values: List[Optional[float]]


class LifecycleCcuComparisonResponse(BaseModel):
    period: ComparisonPeriod
    month_offsets: List[int]
    client_month_count: int
    all_recommended_common_max_offset: Optional[int]
    coverage_note: str
    series: List[LifecycleCcuSeriesResponse]


class ProfileRecommendationsResponse(BaseModel):
    input_profile: GameProfileSummaryResponse
    comparison_period: ComparisonPeriod
    recommendations: List[ProfileGameRecommendationItemResponse]
    ccu_comparison: CcuComparisonResponse
    lifecycle_ccu_comparison: LifecycleCcuComparisonResponse
    warnings: List[str]


class DatasetStatisticsResponse(BaseModel):
    consecutive_monthly_pairs: Optional[int]
    distinct_games_with_pairs: Optional[int]
    input_month_min: Optional[str]
    input_month_max: Optional[str]
    target_month_min: Optional[str]
    target_month_max: Optional[str]
    raw_monthly_observations: Optional[int]
    raw_monthly_distinct_games: Optional[int]
    dataset1_unique_games: Optional[int]
    monthly_games_matching_dataset1: Optional[int]
    monthly_games_without_dataset1_match: Optional[int]
    genuine_zero_target_rows: Optional[int]


class CcuDistributionResponse(BaseModel):
    count: Optional[int]
    zero_count: Optional[int]
    zero_percent: Optional[float]
    mean: Optional[float]
    median: Optional[float]
    percentile_25: Optional[float]
    percentile_75: Optional[float]
    iqr: Optional[float]
    percentile_95: Optional[float]
    percentile_99: Optional[float]
    maximum: Optional[float]
    raw_skewness: Optional[float]
    log1p_skewness: Optional[float]


class MonthlyActivityPointResponse(BaseModel):
    month: str
    observed_games: int
    pair_count: int
    mean_target_ccu: float
    median_target_ccu: float


class ChronologicalSplitResponse(BaseModel):
    split: str
    target_month_start: Optional[str]
    target_month_end: Optional[str]
    row_count: int
    game_count: int


class ProductionModelMetadataResponse(BaseModel):
    model_name: str
    feature_configuration: str
    feature_count: int
    feature_columns: List[str]
    target_transformation: str
    minimum_history_months: int
    training_row_count: int


class OverviewResponse(BaseModel):
    dataset_statistics: Optional[DatasetStatisticsResponse]
    ccu_distribution: Optional[CcuDistributionResponse]
    monthly_activity: List[MonthlyActivityPointResponse]
    chronological_splits: List[ChronologicalSplitResponse]
    production_model: Optional[ProductionModelMetadataResponse]
    warnings: List[str]


class TrainingEligibilityResponse(BaseModel):
    raw_monthly_observations: Optional[int]
    valid_average_observations: Optional[int]
    games_with_valid_observations: Optional[int]
    inputs_meeting_min_history: Optional[int]
    inputs_below_min_history: Optional[int]
    eligible_training_examples: Optional[int]
    unique_training_games: Optional[int]
    genuine_zero_targets: Optional[int]
    metadata_matched_games: Optional[int]
    games_without_metadata_match: Optional[int]
    internal_missing_next_month_gaps: Optional[int]
    terminal_observations_without_next_month: Optional[int]
    duplicate_appid_month_groups: Optional[int]
    invalid_monthly_appid_rows: Optional[int]
    invalid_month_rows: Optional[int]


class CcuGroupSummaryResponse(BaseModel):
    group: str
    boundary: str
    row_count: int
    input_ccu_min: float
    input_ccu_max: float
    target_mean: float
    target_median: float
    target_p25: float
    target_p75: float
    analysis_split: str


class MissingnessItemResponse(BaseModel):
    feature: str
    missing_count: int
    missing_percent: float
    dtype: str


class RowRetentionScenarioResponse(BaseModel):
    scenario: str
    rows_available: int
    percent_of_dataset: float
    rows_not_available: int


class CalendarSeasonalityPointResponse(BaseModel):
    month_number: int
    month_label: str
    years_observed: int
    avg_observed_games: float
    mean_of_monthly_means: float
    mean_of_monthly_medians: float


class FeatureCorrelationItemResponse(BaseModel):
    feature: str
    pair_count: int
    pearson_with_target: float
    spearman_with_target: float
    analysis_split: str


class ExperimentalEvaluationRowResponse(BaseModel):
    experiment_source: str
    model_name: str
    feature_configuration: str
    target_transformation: str
    split: str
    cohort: str
    row_count: Optional[int]
    mae: float
    rmse: float
    r2: float
    median_absolute_error: float


class FeatureImportanceItemResponse(BaseModel):
    feature: str
    importance: float
    model_name: str
    feature_configuration: str
    target_transformation: str
    experiment_source: str


class CcuGroupErrorRowResponse(BaseModel):
    experiment_source: str
    model_name: str
    feature_configuration: str
    target_transformation: str
    split: str
    cohort: str
    ccu_group: str
    boundary: str
    row_count: int
    mae: float
    rmse: float
    r2: float
    median_absolute_error: float


class MonthlyActualVsPredictedPointResponse(BaseModel):
    month: str
    observation_count: int
    mean_actual_ccu: float
    mean_predicted_ccu: float
    median_actual_ccu: float
    median_predicted_ccu: float
    mae: float
    median_absolute_error: float


class CcuBandActualVsPredictedResponse(BaseModel):
    band: str
    observation_count: int
    mean_actual_ccu: float
    mean_predicted_ccu: float
    median_actual_ccu: float
    median_predicted_ccu: float
    mae: float
    median_absolute_error: float


class ResidualBucketResponse(BaseModel):
    bucket: str
    observation_count: int
    share_percent: float


class DerivedConfusionMatrixResponse(BaseModel):
    experiment_source: str
    model_name: str
    target_transformation: str
    split: str
    cohort: str
    labels: List[str]
    thresholds_note: str
    matrix: List[List[int]]
    total_observations: int


class PredictionComparisonSummaryResponse(BaseModel):
    experiment_source: str
    model_name: str
    target_transformation: str
    split: str
    cohort: str
    total_observations: int
    mean_residual: float
    median_residual: float
    p10_residual: float
    p25_residual: float
    p75_residual: float
    p90_residual: float
    mae: float
    median_absolute_error: float
    monthly_series: List[MonthlyActualVsPredictedPointResponse]
    ccu_bands: List[CcuBandActualVsPredictedResponse]
    residual_buckets: List[ResidualBucketResponse]
    derived_confusion_matrix: Optional[DerivedConfusionMatrixResponse] = None


class AnalysisResponse(BaseModel):
    dataset_statistics: Optional[DatasetStatisticsResponse]
    training_eligibility: Optional[TrainingEligibilityResponse]
    ccu_distribution: Optional[CcuDistributionResponse]
    ccu_groups: List[CcuGroupSummaryResponse]
    missingness: List[MissingnessItemResponse]
    row_retention: List[RowRetentionScenarioResponse]
    monthly_activity: List[MonthlyActivityPointResponse]
    calendar_seasonality: List[CalendarSeasonalityPointResponse]
    feature_correlations: List[FeatureCorrelationItemResponse]
    chronological_splits: List[ChronologicalSplitResponse]
    production_model: Optional[ProductionModelMetadataResponse]
    experimental_evaluations: List[ExperimentalEvaluationRowResponse]
    feature_importance: List[FeatureImportanceItemResponse]
    ccu_group_errors: List[CcuGroupErrorRowResponse]
    prediction_comparison: Optional[PredictionComparisonSummaryResponse]
    warnings: List[str]


def _serialize_game(record: GameRecord) -> GameSummaryResponse:
    return GameSummaryResponse(
        app_id=record.app_id,
        name=record.name,
        genres=list(record.genres),
        categories=list(record.categories),
        tags=list(record.tags),
        has_ccu_history=record.has_ccu_history,
    )


def _serialize_ccu_points(
    points: Sequence[MonthlyCcuPoint],
) -> List[MonthlyCcuPointResponse]:
    return [
        MonthlyCcuPointResponse(month=point.month, avg_players=point.avg_players)
        for point in points
    ]


app = FastAPI(title="Steam Monthly CCU Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/predict")
def predict(request: PredictionRequest) -> Dict[str, object]:
    if not request.game_name.strip():
        raise HTTPException(
            status_code=422,
            detail="game_name must be a non-empty string.",
        )
    observations = [
        observation.model_dump()
        for observation in request.observations
    ]
    try:
        return predict_next_month_ccu(request.game_name, observations)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Production prediction model is unavailable.",
        ) from None
    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error


@app.get("/api/games/metadata-options", response_model=MetadataOptionsResponse)
def game_metadata_options() -> MetadataOptionsResponse:
    try:
        catalog = get_recommendation_catalog()
        options = catalog.get_metadata_options()
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Game recommendation catalog is unavailable.",
        ) from None
    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    return MetadataOptionsResponse(
        genres=list(options.genres),
        categories=list(options.categories),
        tags=list(options.tags),
    )


@app.post(
    "/api/recommendations/profile",
    response_model=ProfileRecommendationsResponse,
)
def profile_recommendations(
    request: GameProfileRecommendationRequest,
) -> ProfileRecommendationsResponse:
    parsed_points: List[MonthlyCcuPoint] = []
    for obs in request.monthly_ccu:
        if obs.avg_players is None:
            raise HTTPException(
                status_code=422,
                detail=f"Average CCU for {obs.month} is required and cannot be empty.",
            )
        parsed_points.append(
            MonthlyCcuPoint(month=obs.month, avg_players=float(obs.avg_players))
        )

    profile = GameProfileInput(
        game_name=request.game_name,
        launch_date=request.launch_date,
        price=float(request.price),
        genres=tuple(request.genres),
        categories=tuple(request.categories),
        tags=tuple(request.tags),
        monthly_ccu=tuple(parsed_points),
    )
    try:
        catalog = get_recommendation_catalog()
        result = recommend_for_profile(
            catalog,
            profile,
            comparison_period=request.comparison_period,
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Game recommendation catalog is unavailable.",
        ) from None
    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    return ProfileRecommendationsResponse(
        input_profile=GameProfileSummaryResponse(
            game_name=result.input_profile.game_name,
            launch_date=result.input_profile.launch_date,
            price=result.input_profile.price,
            genres=list(result.input_profile.genres),
            categories=list(result.input_profile.categories),
            tags=list(result.input_profile.tags),
            monthly_ccu=_serialize_ccu_points(result.input_profile.monthly_ccu),
        ),
        comparison_period=result.comparison_period,
        recommendations=[
            ProfileGameRecommendationItemResponse(
                app_id=rec.game.app_id,
                name=rec.game.name,
                release_date=rec.game.release_date,
                price=rec.game.price,
                genres=list(rec.game.genres),
                categories=list(rec.game.categories),
                tags=list(rec.game.tags),
                has_ccu_history=rec.game.has_ccu_history,
                similarity_score=rec.similarity_score,
                shared_genres=list(rec.shared_genres),
                shared_categories=list(rec.shared_categories),
                shared_tags=list(rec.shared_tags),
                missing_from_recommended_genres=list(
                    rec.missing_from_recommended_genres
                ),
                missing_from_recommended_categories=list(
                    rec.missing_from_recommended_categories
                ),
                missing_from_recommended_tags=list(
                    rec.missing_from_recommended_tags
                ),
                extra_in_recommended_genres=list(
                    rec.extra_in_recommended_genres
                ),
                extra_in_recommended_categories=list(
                    rec.extra_in_recommended_categories
                ),
                extra_in_recommended_tags=list(
                    rec.extra_in_recommended_tags
                ),
                price_comparison=PriceComparisonResponse(
                    **rec.price_comparison.__dict__
                ),
                launch_date_comparison=LaunchDateComparisonResponse(
                    **rec.launch_date_comparison.__dict__
                ),
                explanation=rec.explanation,
                ccu_history=_serialize_ccu_points(rec.ccu_history),
            )
            for rec in result.recommendations
        ],
        ccu_comparison=CcuComparisonResponse(
            months=list(result.ccu_comparison.months),
            series=[
                CcuComparisonSeriesResponse(
                    app_id=series.app_id,
                    name=series.name,
                    role=series.role,
                    has_ccu_history=series.has_ccu_history,
                    observed_months=series.observed_months,
                    values=list(series.values),
                )
                for series in result.ccu_comparison.series
            ],
        ),
        lifecycle_ccu_comparison=LifecycleCcuComparisonResponse(
            period=result.lifecycle_ccu_comparison.period,
            month_offsets=list(result.lifecycle_ccu_comparison.month_offsets),
            client_month_count=result.lifecycle_ccu_comparison.client_month_count,
            all_recommended_common_max_offset=(
                result.lifecycle_ccu_comparison.all_recommended_common_max_offset
            ),
            coverage_note=result.lifecycle_ccu_comparison.coverage_note,
            series=[
                LifecycleCcuSeriesResponse(
                    app_id=series.app_id,
                    name=series.name,
                    role=series.role,
                    release_date=series.release_date,
                    has_ccu_history=series.has_ccu_history,
                    has_release_date=series.has_release_date,
                    observed_months=series.observed_months,
                    skipped_pre_launch_months=series.skipped_pre_launch_months,
                    values=list(series.values),
                )
                for series in result.lifecycle_ccu_comparison.series
            ],
        ),
        warnings=list(result.warnings),
    )


@app.get("/api/games/search", response_model=GameSearchResponse)
def search_games(
    q: str = Query(..., min_length=1, description="Game title to search"),
) -> GameSearchResponse:
    if not q.strip():
        raise HTTPException(
            status_code=422,
            detail="q must be a non-empty string.",
        )
    try:
        catalog = get_recommendation_catalog()
        lookup = lookup_game(catalog, q)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Game recommendation catalog is unavailable.",
        ) from None
    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    return GameSearchResponse(
        status=lookup.status,
        query=lookup.query,
        message=lookup.message,
        game=_serialize_game(lookup.game) if lookup.game is not None else None,
        candidates=[_serialize_game(candidate) for candidate in lookup.candidates],
    )


@app.get(
    "/api/games/{app_id}/recommendations",
    response_model=GameRecommendationsResponse,
)
def game_recommendations(
    app_id: int = Path(..., ge=0, description="Steam AppID"),
    limit: int = Query(5, ge=1, le=50, description="Maximum recommendations"),
) -> GameRecommendationsResponse:
    try:
        catalog = get_recommendation_catalog()
        result = recommend_similar_games(catalog, app_id=app_id, limit=limit)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Game recommendation catalog is unavailable.",
        ) from None
    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    if result.lookup.status == "not_found" or result.lookup.game is None:
        raise HTTPException(
            status_code=404,
            detail=result.lookup.message,
        )

    return GameRecommendationsResponse(
        selected_game=_serialize_game(result.lookup.game),
        recommendations=[
            GameRecommendationItemResponse(
                app_id=rec.game.app_id,
                name=rec.game.name,
                genres=list(rec.game.genres),
                categories=list(rec.game.categories),
                tags=list(rec.game.tags),
                has_ccu_history=rec.game.has_ccu_history,
                similarity_score=rec.similarity_score,
                shared_genres=list(rec.shared_genres),
                shared_categories=list(rec.shared_categories),
                shared_tags=list(rec.shared_tags),
                explanation=rec.explanation,
                ccu_history=_serialize_ccu_points(rec.ccu_history),
            )
            for rec in result.recommendations
        ],
        selected_ccu_history=_serialize_ccu_points(result.selected_ccu_history),
        ccu_comparison=CcuComparisonResponse(
            months=list(result.ccu_comparison.months),
            series=[
                CcuComparisonSeriesResponse(
                    app_id=series.app_id,
                    name=series.name,
                    role=series.role,
                    has_ccu_history=series.has_ccu_history,
                    observed_months=series.observed_months,
                    values=list(series.values),
                )
                for series in result.ccu_comparison.series
            ],
        ),
        warnings=list(result.warnings),
    )


@app.get("/api/overview", response_model=OverviewResponse)
def overview() -> OverviewResponse:
    result = get_overview_summary()
    return OverviewResponse(
        dataset_statistics=(
            DatasetStatisticsResponse(**result.dataset_statistics.__dict__)
            if result.dataset_statistics is not None
            else None
        ),
        ccu_distribution=(
            CcuDistributionResponse(**result.ccu_distribution.__dict__)
            if result.ccu_distribution is not None
            else None
        ),
        monthly_activity=[
            MonthlyActivityPointResponse(**point.__dict__)
            for point in result.monthly_activity
        ],
        chronological_splits=[
            ChronologicalSplitResponse(**split.__dict__)
            for split in result.chronological_splits
        ],
        production_model=(
            ProductionModelMetadataResponse(
                model_name=result.production_model.model_name,
                feature_configuration=result.production_model.feature_configuration,
                feature_count=result.production_model.feature_count,
                feature_columns=list(result.production_model.feature_columns),
                target_transformation=result.production_model.target_transformation,
                minimum_history_months=result.production_model.minimum_history_months,
                training_row_count=result.production_model.training_row_count,
            )
            if result.production_model is not None
            else None
        ),
        warnings=list(result.warnings),
    )


@app.get("/api/analysis", response_model=AnalysisResponse)
def analysis() -> AnalysisResponse:
    result = get_analysis_summary()
    return AnalysisResponse(
        dataset_statistics=(
            DatasetStatisticsResponse(**result.dataset_statistics.__dict__)
            if result.dataset_statistics is not None
            else None
        ),
        training_eligibility=(
            TrainingEligibilityResponse(**result.training_eligibility.__dict__)
            if result.training_eligibility is not None
            else None
        ),
        ccu_distribution=(
            CcuDistributionResponse(**result.ccu_distribution.__dict__)
            if result.ccu_distribution is not None
            else None
        ),
        ccu_groups=[
            CcuGroupSummaryResponse(**item.__dict__)
            for item in result.ccu_groups
        ],
        missingness=[
            MissingnessItemResponse(**item.__dict__)
            for item in result.missingness
        ],
        row_retention=[
            RowRetentionScenarioResponse(**item.__dict__)
            for item in result.row_retention
        ],
        monthly_activity=[
            MonthlyActivityPointResponse(**point.__dict__)
            for point in result.monthly_activity
        ],
        calendar_seasonality=[
            CalendarSeasonalityPointResponse(**point.__dict__)
            for point in result.calendar_seasonality
        ],
        feature_correlations=[
            FeatureCorrelationItemResponse(**item.__dict__)
            for item in result.feature_correlations
        ],
        chronological_splits=[
            ChronologicalSplitResponse(**split.__dict__)
            for split in result.chronological_splits
        ],
        production_model=(
            ProductionModelMetadataResponse(
                model_name=result.production_model.model_name,
                feature_configuration=result.production_model.feature_configuration,
                feature_count=result.production_model.feature_count,
                feature_columns=list(result.production_model.feature_columns),
                target_transformation=result.production_model.target_transformation,
                minimum_history_months=result.production_model.minimum_history_months,
                training_row_count=result.production_model.training_row_count,
            )
            if result.production_model is not None
            else None
        ),
        experimental_evaluations=[
            ExperimentalEvaluationRowResponse(**item.__dict__)
            for item in result.experimental_evaluations
        ],
        feature_importance=[
            FeatureImportanceItemResponse(**item.__dict__)
            for item in result.feature_importance
        ],
        ccu_group_errors=[
            CcuGroupErrorRowResponse(**item.__dict__)
            for item in result.ccu_group_errors
        ],
        prediction_comparison=(
            PredictionComparisonSummaryResponse(
                experiment_source=result.prediction_comparison.experiment_source,
                model_name=result.prediction_comparison.model_name,
                target_transformation=result.prediction_comparison.target_transformation,
                split=result.prediction_comparison.split,
                cohort=result.prediction_comparison.cohort,
                total_observations=result.prediction_comparison.total_observations,
                mean_residual=result.prediction_comparison.mean_residual,
                median_residual=result.prediction_comparison.median_residual,
                p10_residual=result.prediction_comparison.p10_residual,
                p25_residual=result.prediction_comparison.p25_residual,
                p75_residual=result.prediction_comparison.p75_residual,
                p90_residual=result.prediction_comparison.p90_residual,
                mae=result.prediction_comparison.mae,
                median_absolute_error=result.prediction_comparison.median_absolute_error,
                monthly_series=[
                    MonthlyActualVsPredictedPointResponse(**pt.__dict__)
                    for pt in result.prediction_comparison.monthly_series
                ],
                ccu_bands=[
                    CcuBandActualVsPredictedResponse(**band.__dict__)
                    for band in result.prediction_comparison.ccu_bands
                ],
                residual_buckets=[
                    ResidualBucketResponse(**bucket.__dict__)
                    for bucket in result.prediction_comparison.residual_buckets
                ],
            )
            if result.prediction_comparison is not None
            else None
        ),
        warnings=list(result.warnings),
    )

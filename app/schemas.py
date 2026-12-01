"""Request and response models for the API."""
from __future__ import annotations

from datetime import date as Date,datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class DayEntry(BaseModel):
    date: Date
    stress: float = Field(..., ge=1, le=5, description="1 = very relaxed ... 5 = highly stressed")
    mood: Optional[float] = Field(None, ge=1, le=5)
    fatigue: Optional[float] = Field(None, ge=1, le=5, description="PMSys scale: 1 = always tired, 5 = very fresh")
    soreness: Optional[float] = Field(None, ge=1, le=5)
    readiness: Optional[float] = Field(None, ge=0, le=10)
    se_last_night: Optional[float] = Field(
        None, ge=0, le=100, description="Sleep efficiency (%) of the night that ended this morning"
    )


class PredictRequest(BaseModel):
    history: list[DayEntry] = Field(
        default_factory=list, description="Legacy daily entries, oldest first. The LAST entry is today."
    )
    source: Optional[Literal['synthetic','pmdata','lifesnaps_multimodal']]=None
    user_id: Optional[str]=Field(None,min_length=1,max_length=100,pattern=r'^[A-Za-z0-9_-]+$')
    date: Optional[Date]=None
    timezone: Optional[str]=None
    subjective: Optional['SubjectiveInput']=None
    behavioral: Optional['BehavioralInput']=None
    physiological: Optional['PhysiologicalInput']=None
    observed_at: Optional[datetime]=None
    include_drivers: bool=True

    @model_validator(mode='after')
    def _input(self):
        if self.source=='lifesnaps_multimodal' or self.user_id:
            if not self.user_id:raise ValueError('user_id is required for multimodal inference')
        elif not self.history:raise ValueError('history is required for legacy inference')
        return self

    @field_validator("history")
    @classmethod
    def _unique_sorted(cls, v: list[DayEntry]):
        dates = [d.date for d in v]
        if len(set(dates)) != len(dates):
            raise ValueError("history has duplicate dates")
        return sorted(v, key=lambda d: d.date)


class PredictResponse(BaseModel):
    date: Date
    predicted_se: float
    interval90: list[float]
    prob_se_below_threshold: float
    threshold: float
    model: str
    model_version: str='legacy'
    modalities_used: list[str]=Field(default_factory=list)
    cold_start: bool=False
    nights_logged: int=0
    calibration_status: Optional[str]=None
    risk_method: Optional[str]=None
    drivers: Optional[dict]=None
    prediction_id: Optional[int]=None


class SyntheticRequest(BaseModel):
    n_participants: int = Field(16, ge=2, le=200)
    n_days: int = Field(150, ge=20, le=730)
    effect_scale: float = Field(1.0, ge=0, le=5, description="0 = null control (stress has no effect)")
    effect_shape: Literal["linear", "threshold"] = "linear"
    seed: int = 42
    save_csv: bool = False


class TrainRequest(BaseModel):
    source: Literal["synthetic", "pmdata", "lifesnaps_multimodal"] = "synthetic"
    kind: Literal["ridge", "mixed_effects", "mixed_effects_anchored", "random_forest", "hgb", "hgb_monotone",
                  "mlp", "ensemble"] = Field(
        "hgb_monotone",
        description="'ensemble' stacks ridge, mixed_effects, random_forest, hgb_monotone and mlp (slow with "
                    "evaluate=true). 'mixed_effects_anchored' is the post-hoc variant of 'mixed_effects'.")
    feature_set: Literal['stress_only','stress_baseline','full','baseline_only','subjective','behavioral','physiological','all_3_modalities']='stress_baseline'
    baseline_mode: Literal["expanding", "ewm", "shrunk"] = Field(
        "expanding",
        description="Personal SE baseline used as the anchor and as the se_baseline feature: mean of all past "
                    "nights (expanding), recency-weighted mean (ewm, half-life from config) or shrunk toward the "
                    "training mean for people with few nights (shrunk).")
    sample_weighting: Literal["none", "balanced", "poor_nights"] = Field(
        "none",
        description="balanced: each participant counts equally; poor_nights: nights with SE below the "
                    "threshold get weight 1 + poor_weight (rows are rescaled to mean weight 1).")
    poor_weight: float = Field(1.0, ge=0, le=10, description="lambda for sample_weighting='poor_nights'")
    evaluate: bool = True
    synthetic: Optional[SyntheticRequest] = None
    augment_ratio: float = Field(
        0.0, ge=0, le=5,
        description="Real sources only: add this many synthetic participants per real one, generated "
                    "from an SCM calibrated on the training data",
    )

    @model_validator(mode="after")
    def _check(self):
        if self.source=='lifesnaps_multimodal':
            if 'kind' not in self.model_fields_set:self.kind='ridge'
            if 'feature_set' not in self.model_fields_set:self.feature_set='all_3_modalities'
            if self.kind not in {'ridge','random_forest','ensemble'}:raise ValueError('Multimodal models: ridge, random_forest, ensemble')
            if self.feature_set in {'stress_only','stress_baseline','full'}:raise ValueError('Use a multimodal feature set')
            if self.augment_ratio or self.sample_weighting!='none' or self.baseline_mode!='expanding':
                raise ValueError('Multimodal serving uses no augmentation or sample weighting and expanding history')
        elif self.feature_set not in {'stress_only','stress_baseline','full'}:raise ValueError('Use a legacy feature set for PMData/synthetic')
        if self.kind in {"mixed_effects", "mixed_effects_anchored"} and self.sample_weighting != "none":
            raise ValueError("sample weights are not applied to the mixed-effects models; use sample_weighting='none'")
        if self.source == "synthetic" and self.augment_ratio > 0:
            raise ValueError("augment_ratio only applies to real data (source='pmdata')")
        return self


class SubjectiveInput(BaseModel):
    stress: Optional[float]=Field(None,ge=1,le=5,allow_inf_nan=False)
    mood: Optional[float]=Field(None,ge=1,le=5,allow_inf_nan=False)
    fatigue: Optional[float]=Field(None,ge=1,le=5,allow_inf_nan=False)
    tension_share: Optional[float]=Field(None,ge=0,le=1,allow_inf_nan=False,description='Preferred LifeSnaps-compatible tension answer/share')


class BehavioralInput(BaseModel):
    steps: Optional[float]=Field(None,ge=0,allow_inf_nan=False)
    calories: Optional[float]=Field(None,ge=0,allow_inf_nan=False)
    distance: Optional[float]=Field(None,ge=0,allow_inf_nan=False)
    steps_coverage: Optional[float]=Field(None,ge=0,le=1)
    calories_coverage: Optional[float]=Field(None,ge=0,le=1)
    distance_coverage: Optional[float]=Field(None,ge=0,le=1)
    active_mins: Optional[float]=Field(None,ge=0,le=1440)
    lightly_active_minutes: Optional[float]=Field(None,ge=0,le=1440)
    moderately_active_minutes: Optional[float]=Field(None,ge=0,le=1440)
    very_active_minutes: Optional[float]=Field(None,ge=0,le=1440)
    sedentary_minutes: Optional[float]=Field(None,ge=0,le=1440)
    summary_date: Optional[Date]=None
    window_end: Optional[datetime]=None


class PhysiologicalInput(BaseModel):
    bpm: Optional[float]=Field(None,gt=0,le=250)
    bpm_std: Optional[float]=Field(None,ge=0,le=250)
    bpm_max: Optional[float]=Field(None,gt=0,le=250)
    bpm_coverage: Optional[float]=Field(None,ge=0,le=1)
    resting_hr: Optional[float]=Field(None,gt=0,le=250)
    rmssd: Optional[float]=Field(None,ge=0,le=1000)
    summary_date: Optional[Date]=None
    window_end: Optional[datetime]=None


class WhatIfRequest(PredictRequest):
    stress_levels: list[float]=Field(default_factory=lambda:[1.,2.,3.,4.,5.],min_length=1,max_length=21)
    scenario: dict[str,float]=Field(default_factory=dict)

    @model_validator(mode='after')
    def _scenario(self):
        limits={'stress':(1,5),'tension_share':(0,1),'steps':(0,100000),'calories':(0,20000),'distance':(0,200000),'bpm':(1,250)}
        import math
        for key,value in self.scenario.items():
            if key not in limits or not math.isfinite(value) or not limits[key][0]<=value<=limits[key][1]:raise ValueError('Invalid what-if scenario')
        if any(not math.isfinite(v) or not 1<=v<=5 for v in self.stress_levels):raise ValueError('Stress levels must be 1..5')
        return self


class EveningLog(PredictRequest):
    source: Literal['lifesnaps_multimodal']='lifesnaps_multimodal'
    user_id: str=Field(...,min_length=1,max_length=100,pattern=r'^[A-Za-z0-9_-]+$')


class MorningLog(BaseModel):
    user_id: str=Field(...,min_length=1,max_length=100,pattern=r'^[A-Za-z0-9_-]+$')
    date: Date=Field(...,description='Forecast evening date; outcome is measured the next morning')
    sleep_efficiency: float=Field(...,ge=0,le=100,allow_inf_nan=False)
    timezone: Optional[str]=None


PredictRequest.model_rebuild()
WhatIfRequest.model_rebuild()
EveningLog.model_rebuild()

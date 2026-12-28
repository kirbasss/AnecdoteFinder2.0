from __future__ import annotations

from datetime import datetime, time

from pydantic import BaseModel, Field

from db.models import MailingFrequency, RecommendationMode


class UserSettingsResponse(BaseModel):
    user_id: int
    mailing_enabled: bool
    mailing_frequency: MailingFrequency
    mailing_time: time
    last_mailing_sent_at: datetime | None
    recommendation_mode: RecommendationMode
    view_repeat_days: int | None
    dislike_repeat_days: int | None
    notifications_enabled: bool


class UserSettingsPatchRequest(BaseModel):
    mailing_enabled: bool | None = None
    mailing_frequency: MailingFrequency | None = None
    mailing_time: time | None = None
    recommendation_mode: RecommendationMode | None = None
    view_repeat_days: int | None = Field(default=None, ge=0, le=3650)
    dislike_repeat_days: int | None = Field(default=None, ge=0, le=3650)
    notifications_enabled: bool | None = None


class HistoryResetResponse(BaseModel):
    user_id: int
    deleted_interactions_count: int
    deleted_feed_sessions_count: int

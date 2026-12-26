from datetime import date, timedelta, datetime
from enum import Enum
import io
import json
import os
import asyncio
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader


# =====================================================
# 1. CONFIGURATION
# =====================================================

load_dotenv(find_dotenv())

API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY) if API_KEY else None

DEFAULT_DEADLINE = date(2026, 12, 15)
DEFAULT_START_TIME = "09:00"

# Backlog timer: change this value whenever required.
BACKLOG_DELAY_MINUTES = 3

# Backend checks the timer every 2 seconds.
BACKLOG_CHECK_INTERVAL_SECONDS = 2

# Default daily study hours.
DEFAULT_DAILY_HOURS = 4.0


def create_default_config():
    return PlanConfig(
        goal_title="My Study Plan",
        deadline=DEFAULT_DEADLINE,
        default_start_time=DEFAULT_START_TIME,
        priority_mode=PriorityMode.AUTO_AI,
        backlog_on_weekend_or_end=True,
        performance_score=100.0,
        daily_available_hours=DEFAULT_DAILY_HOURS
    )


def get_gemini_completion(
    prompt_content,
    model="gemini-3.6-flash",
    temperature=0.0,
    response_mime_type=None
):
    if not client:
        raise ValueError("GEMINI_API_KEY missing. Check your .env file.")

    config_kwargs = {"temperature": temperature}

    if response_mime_type:
        config_kwargs["response_mime_type"] = response_mime_type

    response = client.models.generate_content(
        model=model,
        contents=prompt_content,
        config=types.GenerateContentConfig(**config_kwargs)
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text


# =====================================================
# 2. ENUMS
# =====================================================

class DayState(str, Enum):
    PLAN_DAY = "PLAN_DAY"
    DECLINE_DAY = "DECLINE_DAY"
    PARTIAL_DAY = "PARTIAL_DAY"
    BACKLOG_DAY = "BACKLOG_DAY"


class PriorityMode(str, Enum):
    MANUAL = "MANUAL"
    AUTO_AI = "AUTO_AI"


class TopicStatus(str, Enum):
    PENDING = "PENDING"
    DONE = "DONE"
    BACKLOG = "BACKLOG"


# =====================================================
# 3. DATA MODELS
# =====================================================

class TopicItem(BaseModel):
    id: str
    subject: str
    title: str

    subtopics: List[str] = Field(default_factory=list)

    estimated_hours: float = 1.5
    difficulty: str = "medium"

    manual_priority: Optional[int] = None
    ai_reason: Optional[str] = None

    status: TopicStatus = TopicStatus.PENDING


class TopicPriorityUpdate(BaseModel):
    id: str
    manual_priority: Optional[int] = None


class ArrangeTopicsRequest(BaseModel):
    mode: PriorityMode = PriorityMode.MANUAL
    updated_topics: Optional[List[TopicItem]] = None
    topic_priorities: Optional[List[TopicPriorityUpdate]] = None


class CalendarDayRule(BaseModel):
    day_date: date
    state: DayState = DayState.PLAN_DAY
    available_hours: float = Field(default=4.0, ge=0, le=24)
    start_time: Optional[str] = DEFAULT_START_TIME
    preferred_window: Optional[str] = "evening"
    sleep_cycle_note: Optional[str] = None


class PlanConfig(BaseModel):
    goal_title: str = "My Study Plan"
    deadline: date = DEFAULT_DEADLINE
    default_start_time: str = DEFAULT_START_TIME
    priority_mode: PriorityMode = PriorityMode.AUTO_AI
    backlog_on_weekend_or_end: bool = True
    performance_score: float = 100.0
    daily_available_hours: float = Field(
        default=DEFAULT_DAILY_HOURS,
        ge=0.5,
        le=24
    )


class ScheduledBlock(BaseModel):
    day_date: date
    topic_id: str
    topic_title: str
    hours: float
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    window: Optional[str] = None
    is_backlog: bool = False
    reason: Optional[str] = None


class ScheduleResponse(BaseModel):
    target_warning: Optional[str] = None
    blocks: List[ScheduledBlock]
    backlog_topics: List[TopicItem]


class ArrangeTopicsResponse(BaseModel):
    topics: List[TopicItem]
    updated_schedule: Optional[ScheduleResponse] = None


class DayScheduleChangeRequest(BaseModel):
    target_date: date
    new_available_hours: float = Field(ge=0, le=24)
    new_start_time: Optional[str] = None
    new_window: Optional[str] = None
    completed_topic_ids: List[str] = Field(default_factory=list)
    apply_time_to_future_and_rearrange: Optional[bool] = None


class DayScheduleChangeResponse(BaseModel):
    needs_confirmation: bool
    prompt_message: Optional[str] = None
    updated_schedule: Optional[ScheduleResponse] = None


class CalendarDayOverviewItem(BaseModel):
    day_date: date
    state: DayState
    available_hours: float
    planned_hours: float
    start_time: Optional[str] = None
    preferred_window: Optional[str] = None
    blocks: List[ScheduledBlock] = Field(default_factory=list)


class ProgressSummaryResponse(BaseModel):
    goal_title: str
    deadline: date

    total_topics: int
    done_topics: int
    pending_topics: int
    backlog_topics: int

    completion_percentage: float

    total_estimated_hours: float
    completed_hours: float
    remaining_hours: float

    hours_completion_percentage: float

    target_warning: Optional[str] = None


# =====================================================
# 4. TIME HELPERS (FULL 24-HOUR HH:MM)
# =====================================================

def normalize_hhmm(time_str: Optional[str], fallback: str = DEFAULT_START_TIME) -> str:
    if not time_str:
        return fallback
    raw = str(time_str).strip()
    parts = raw.split(":")
    if len(parts) >= 2:
        try:
            hh = int(parts[0])
            mm = int(parts[1][:2])
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                return f"{hh:02d}:{mm:02d}"
        except ValueError:
            pass
    for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M%p"):
        try:
            parsed = datetime.strptime(raw, fmt)
            return parsed.strftime("%H:%M")
        except ValueError:
            continue
    return fallback


def add_hours_to_hhmm(start_hhmm: str, hours_to_add: float) -> str:
    norm = normalize_hhmm(start_hhmm)
    hh, mm = map(int, norm.split(":"))
    total_minutes = (hh * 60 + mm + max(0, round(float(hours_to_add) * 60))) % (24 * 60)
    return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"


# =====================================================
# 5. PDF EXTRACTION
# =====================================================

def extract_text_from_pdf(pdf_bytes: bytes):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    chunks = []

    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            chunks.append(txt)

    return "\n".join(chunks).strip()


# =====================================================
# 6. GEMINI TOPIC EXTRACTION
# =====================================================

def extract_topics_from_sources(
    raw_text=None,
    pdf_bytes=None,
    image_bytes=None,
    image_mime_type="image/jpeg"
):
    if not API_KEY:
        raise ValueError("GEMINI_API_KEY missing. Check your .env file.")

    contents = []

    prompt = """
    Extract all study syllabus topics and subtopics
    from the given text, PDF or image.

    Rules:
    1. Do not miss any syllabus topic.
    2. Remove page numbers and unnecessary headers.
    3. Keep subject names accurate.
    4. Do not merge unrelated topics.
    5. Give realistic estimated hours between 0.5 and 6.
    6. Difficulty must be easy, medium or hard.
    7. Every topic must have a unique ID.
    8. Preserve original topic meaning.

    Return ONLY valid JSON array:

    [
      {
        "id": "topic_1",
        "subject": "Subject Name",
        "title": "Topic Name",
        "subtopics": ["Subtopic 1"],
        "estimated_hours": 2.0,
        "difficulty": "medium"
      }
    ]
    """

    contents.append(prompt)

    combined_text = (raw_text or "").strip()

    if pdf_bytes:
        pdf_text = extract_text_from_pdf(pdf_bytes)
        if pdf_text:
            combined_text += "\n\n" + pdf_text
        else:
            contents.append(
                types.Part.from_bytes(
                    data=pdf_bytes,
                    mime_type="application/pdf"
                )
            )

    if combined_text:
        contents.append(f"Syllabus Text:\n{combined_text}")

    if image_bytes:
        contents.append(
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=image_mime_type
            )
        )

    response = get_gemini_completion(
        contents,
        temperature=0.0,
        response_mime_type="application/json"
    )

    data = json.loads(response)

    if not isinstance(data, list):
        raise ValueError("Invalid topic extraction response.")

    topics = []
    used_ids = set()

    for idx, item in enumerate(data, start=1):
        topic_id = str(item.get("id") or f"topic_{idx}")
        if topic_id in used_ids:
            topic_id = f"topic_{idx}_{len(used_ids) + 1}"
        used_ids.add(topic_id)

        topics.append(
            TopicItem(
                id=topic_id,
                subject=str(item.get("subject") or "General"),
                title=str(item.get("title") or f"Topic {idx}"),
                subtopics=list(item.get("subtopics") or []),
                estimated_hours=max(
                    0.5,
                    min(6.0, float(item.get("estimated_hours") or 1.5))
                ),
                difficulty=str(item.get("difficulty") or "medium").lower()
            )
        )

    return topics


# =====================================================
# 7. TOPIC ARRANGEMENT
# =====================================================

def arrange_topics_with_ai(
    topics: List[TopicItem],
    mode: PriorityMode,
    topic_priorities: Optional[List[TopicPriorityUpdate]] = None
):
    if not topics:
        return []

    if mode == PriorityMode.MANUAL:
        priority_map = {}

        if topic_priorities:
            for item in topic_priorities:
                priority_map[str(item.id)] = item.manual_priority

        for idx, topic in enumerate(topics, start=1):
            if topic.id in priority_map and priority_map[topic.id] is not None:
                topic.manual_priority = priority_map[topic.id]
            elif topic.manual_priority is None:
                topic.manual_priority = idx

            topic.ai_reason = f"Manual priority #{topic.manual_priority}"

        return sorted(
            topics,
            key=lambda t: (
                t.manual_priority is None,
                t.manual_priority if t.manual_priority is not None else 999999
            )
        )

    payload = [
        {
            "id": t.id,
            "subject": t.subject,
            "title": t.title,
            "subtopics": t.subtopics,
            "estimated_hours": t.estimated_hours,
            "difficulty": t.difficulty
        }
        for t in topics
    ]

    prompt = f"""
    Arrange these study topics in the best learning sequence.

    Rules:
    1. Foundation topics first.
    2. Follow topic dependencies.
    3. Difficult topics should get suitable priority.
    4. Do not remove any topic.
    5. Do not create new topics.
    6. Preserve every original topic ID.
    7. Every ID must appear exactly once.

    Return JSON:

    [
      {{
        "id": "topic_1",
        "ai_priority": 1,
        "ai_reason": "Foundation topic"
      }}
    ]

    Topics:
    {json.dumps(payload, ensure_ascii=False)}
    """

    response = get_gemini_completion(
        prompt,
        temperature=0.0,
        response_mime_type="application/json"
    )

    result = json.loads(response)
    priority_map = {}

    for row in result:
        priority_map[str(row["id"])] = (
            int(row.get("ai_priority", 999999)),
            str(row.get("ai_reason", ""))
        )

    for topic in topics:
        priority, reason = priority_map.get(topic.id, (999999, "Default priority"))
        topic.manual_priority = priority
        topic.ai_reason = reason

    return sorted(
        topics,
        key=lambda t: (t.manual_priority if t.manual_priority is not None else 999999)
    )


# =====================================================
# 8. CALENDAR GENERATION
# =====================================================

def ensure_calendar_days(
    start_date: date,
    deadline: date,
    existing_rules: Dict[date, CalendarDayRule],
    default_hours=DEFAULT_DAILY_HOURS,
    default_start_time=DEFAULT_START_TIME
):
    days = []
    current = start_date
    normalized_default_time = normalize_hhmm(default_start_time)

    while current <= deadline:
        if current in existing_rules:
            rule = existing_rules[current]
            rule.start_time = normalize_hhmm(rule.start_time, normalized_default_time)
            days.append(rule)
        else:
            is_weekend = current.weekday() >= 5
            days.append(
                CalendarDayRule(
                    day_date=current,
                    state=(DayState.BACKLOG_DAY if is_weekend else DayState.PLAN_DAY),
                    available_hours=default_hours,
                    start_time=normalized_default_time
                )
            )
        current += timedelta(days=1)

    return days


# =====================================================
# 9. SCHEDULING ENGINE
# =====================================================

def build_schedule(
    topics: List[TopicItem],
    calendar_days: List[CalendarDayRule],
    config: PlanConfig
):
    today = date.today()
    eligible_days = [d for d in calendar_days if d.day_date <= config.deadline]

    pending_topics = [
        t for t in topics
        if t.status != TopicStatus.DONE
    ]

    pending_topics.sort(
        key=lambda t: (
            t.status != TopicStatus.BACKLOG,
            t.manual_priority if t.manual_priority is not None else 999999
        )
    )

    blocks = []
    remaining_hours = {
        t.id: float(t.estimated_hours)
        for t in pending_topics
    }

    default_day_start = normalize_hhmm(config.default_start_time)
    day_capacities = {}
    day_cursors = {}

    for day in eligible_days:
        if day.state == DayState.DECLINE_DAY:
            day_capacities[day.day_date] = 0.0
        elif day.state == DayState.PARTIAL_DAY:
            day_capacities[day.day_date] = max(0.0, float(min(day.available_hours, 1.5)))
        else:
            day_capacities[day.day_date] = max(0.0, float(day.available_hours))
        day_cursors[day.day_date] = normalize_hhmm(day.start_time, default_day_start)

    def allocate_topic_across_days(topic: TopicItem, candidate_days: List[CalendarDayRule], is_backlog_block: bool):
        for day in candidate_days:
            cap = day_capacities.get(day.day_date, 0.0)
            if cap <= 0.000001:
                continue

            rem = remaining_hours.get(topic.id, 0.0)
            if rem <= 0.000001:
                break

            allocated = min(cap, rem)
            allocated_rounded = round(allocated, 2)
            block_start = day_cursors[day.day_date]
            block_end = add_hours_to_hhmm(block_start, allocated_rounded)

            blocks.append(
                ScheduledBlock(
                    day_date=day.day_date,
                    topic_id=topic.id,
                    topic_title=topic.title,
                    hours=allocated_rounded,
                    start_time=block_start,
                    end_time=block_end,
                    window=day.preferred_window,
                    is_backlog=is_backlog_block,
                    reason=topic.ai_reason
                )
            )

            day_cursors[day.day_date] = block_end
            day_capacities[day.day_date] = round(cap - allocated, 6)
            remaining_hours[topic.id] = round(rem - allocated, 6)

    # 1. Normal schedule for non-backlog topics up to deadline
    for topic in pending_topics:
        if topic.status == TopicStatus.BACKLOG:
            continue
        allocate_topic_across_days(topic, eligible_days, is_backlog_block=False)

    # 2. Backlog topics: schedule on future days before deadline; if not completed
    #    before deadline or blocked by backlog, automatically add to Saturday/Sunday.
    future_days_before_deadline = [
        d for d in eligible_days if d.day_date > today
    ]
    weekend_days_before_deadline = [
        d for d in eligible_days if d.day_date.weekday() >= 5
    ]

    for topic in pending_topics:
        if topic.status != TopicStatus.BACKLOG:
            continue

        if config.backlog_on_weekend_or_end:
            allocate_topic_across_days(topic, weekend_days_before_deadline, is_backlog_block=True)
            if remaining_hours.get(topic.id, 0.0) > 0.000001:
                allocate_topic_across_days(topic, future_days_before_deadline, is_backlog_block=True)
        else:
            allocate_topic_across_days(topic, future_days_before_deadline, is_backlog_block=True)
            if remaining_hours.get(topic.id, 0.0) > 0.000001:
                allocate_topic_across_days(topic, weekend_days_before_deadline, is_backlog_block=True)

    blocks.sort(key=lambda b: (b.day_date, b.start_time or default_day_start))

    unscheduled = [
        topic for topic in pending_topics
        if remaining_hours[topic.id] > 0.000001
    ]

    warning = None
    if unscheduled:
        names = ", ".join(topic.title for topic in unscheduled)
        warning = (
            f"These topics could not be completely scheduled by the deadlinen({config.deadline}):{names}.Increase daily study hours or change the deadline."
            #f"Deadline ({config.deadline}) tak ye topics "
           # f"completely schedule nahi ho paye: {names}. "
           # f"Daily study hours increase karein ya deadline change karein."
        )

    return ScheduleResponse(
        target_warning=warning,
        blocks=blocks,
        backlog_topics=unscheduled
    )


# =====================================================
# 10. CALENDAR OVERVIEW
# =====================================================

def build_calendar_overview(calendar_days, blocks, default_start_time=DEFAULT_START_TIME):
    blocks_by_date = {}
    for block in blocks:
        blocks_by_date.setdefault(block.day_date, []).append(block)

    fallback_time = normalize_hhmm(default_start_time)
    overview = []
    for day in calendar_days:
        day_blocks = blocks_by_date.get(day.day_date, [])
        planned_hours = round(sum(b.hours for b in day_blocks), 2)

        overview.append(
            CalendarDayOverviewItem(
                day_date=day.day_date,
                state=day.state,
                available_hours=day.available_hours,
                planned_hours=planned_hours,
                start_time=normalize_hhmm(day.start_time, fallback_time),
                preferred_window=day.preferred_window,
                blocks=day_blocks
            )
        )

    return overview


# =====================================================
# 11. PROGRESS SUMMARY
# =====================================================

def build_progress_summary(topics, schedule, config):
    total_topics = len(topics)
    done_list = [t for t in topics if t.status == TopicStatus.DONE]
    done_topics = len(done_list)
    pending_topics = sum(1 for t in topics if t.status == TopicStatus.PENDING)
    backlog_topics = sum(1 for t in topics if t.status == TopicStatus.BACKLOG)

    completion = round(done_topics / total_topics * 100, 2) if total_topics else 0.0
    total_hours = round(sum(t.estimated_hours for t in topics), 2)
    completed_hours = round(sum(t.estimated_hours for t in done_list), 2)
    remaining_hours = round(max(0, total_hours - completed_hours), 2)
    hours_percentage = round(completed_hours / total_hours * 100, 2) if total_hours else 0.0

    return ProgressSummaryResponse(
        goal_title=config.goal_title,
        deadline=config.deadline,
        total_topics=total_topics,
        done_topics=done_topics,
        pending_topics=pending_topics,
        backlog_topics=backlog_topics,
        completion_percentage=completion,
        total_estimated_hours=total_hours,
        completed_hours=completed_hours,
        remaining_hours=remaining_hours,
        hours_completion_percentage=hours_percentage,
        target_warning=schedule.target_warning
    )


# =====================================================
# 12. TEMPORARY STORAGE
# =====================================================

def create_fresh_store():
    return {
        "config": create_default_config(),
        "topics": [],
        "preview_topics": [],
        "calendar": {},
        "plan_created": False,
        "start_date": None,
        "day_activation": {},
        "backlog_processed_dates": set()
    }


STORE = create_fresh_store()


# =====================================================
# 13. AUTOMATIC BACKLOG ENGINE
# =====================================================

def activate_today_timer():
    if not STORE["plan_created"]:
        return

    today = date.today()
    start = STORE["start_date"]
    deadline = STORE["config"].deadline

    if not start or today < start or today > deadline:
        return

    if today not in STORE["day_activation"]:
        STORE["day_activation"][today] = datetime.now()
        print(f"[BACKLOG TIMER] Started for {today}")


def process_automatic_backlog():
    if not STORE["plan_created"]:
        return

    today = date.today()
    start = STORE["start_date"]
    deadline = STORE["config"].deadline

    if not start or today < start or today > deadline:
        return

    activate_today_timer()
    activation_time = STORE["day_activation"].get(today)
    if not activation_time:
        return

    if today in STORE["backlog_processed_dates"]:
        return

    elapsed_seconds = (datetime.now() - activation_time).total_seconds()
    required_seconds = BACKLOG_DELAY_MINUTES * 60

    if elapsed_seconds < required_seconds:
        return

    cfg = STORE["config"]
    days = ensure_calendar_days(
        start,
        cfg.deadline,
        STORE["calendar"],
        default_hours=cfg.daily_available_hours,
        default_start_time=cfg.default_start_time
    )

    current_schedule = build_schedule(STORE["topics"], days, cfg)
    today_topic_ids = {
        block.topic_id
        for block in current_schedule.blocks
        if block.day_date == today
    }

    moved_topics = []
    for topic in STORE["topics"]:
        if topic.id in today_topic_ids and topic.status == TopicStatus.PENDING:
            topic.status = TopicStatus.BACKLOG
            moved_topics.append(topic.title)

    STORE["backlog_processed_dates"].add(today)
    print("\n========== AUTO BACKLOG ==========")
    print("Date:", today)
    print("Moved topics:", moved_topics)
    print("==================================\n")


async def automatic_backlog_worker():
    while True:
        try:
            process_automatic_backlog()
        except Exception as e:
            print("Automatic backlog error:", e)
        await asyncio.sleep(BACKLOG_CHECK_INTERVAL_SECONDS)


# =====================================================
# 14. FASTAPI APPLICATION
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    worker = asyncio.create_task(automatic_backlog_worker())
    try:
        yield
    finally:
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="AI Syllabus & Calendar Study Planner",
    version="4.1",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =====================================================
# 15. EMPTY PROGRESS
# =====================================================

def empty_progress_summary():
    cfg = STORE["config"]
    return ProgressSummaryResponse(
        goal_title=cfg.goal_title,
        deadline=cfg.deadline,
        total_topics=0,
        done_topics=0,
        pending_topics=0,
        backlog_topics=0,
        completion_percentage=0.0,
        total_estimated_hours=0.0,
        completed_hours=0.0,
        remaining_hours=0.0,
        hours_completion_percentage=0.0,
        target_warning=None
    )


# =====================================================
# 16. ROOT API
# =====================================================

@app.get("/")
def home():
    return {
        "status": "success",
        "message": "AI Syllabus & Calendar Study Planner API is running.",
        "plan_created": STORE["plan_created"],
        "total_topics": len(STORE["topics"]) if STORE["plan_created"] else 0,
        "backlog_timer_minutes": BACKLOG_DELAY_MINUTES,
        "daily_available_hours": STORE["config"].daily_available_hours,
        "default_start_time": STORE["config"].default_start_time
    }


# =====================================================
# 17. APPLICATION STATE
# =====================================================

@app.get("/app/state")
def get_app_state():
    plan_created = STORE["plan_created"]
    return {
        "plan_created": plan_created,
        "goal_title": STORE["config"].goal_title,
        "start_date": str(STORE["start_date"]) if STORE["start_date"] else None,
        "total_topics": len(STORE["topics"]) if plan_created else 0,
        "preview_topics": len(STORE["preview_topics"]),
        "total_study_hours": sum(t.estimated_hours for t in STORE["topics"]) if plan_created else 0,
        "deadline": str(STORE["config"].deadline),
        "default_start_time": STORE["config"].default_start_time,
        "backlog_timer_minutes": BACKLOG_DELAY_MINUTES,
        "backlog_count": sum(1 for t in STORE["topics"] if t.status == TopicStatus.BACKLOG),
        "daily_available_hours": STORE["config"].daily_available_hours
    }


# =====================================================
# 18. TOPIC EXTRACTION API
# =====================================================

@app.post("/topics/extract", response_model=List[TopicItem])
async def extract_topics(
    raw_text: Optional[str] = Form(default=None),
    pdf_file: Optional[UploadFile] = File(default=None),
    image_file: Optional[UploadFile] = File(default=None)
):
    pdf_bytes = None
    image_bytes = None
    mime_type = "image/jpeg"

    if pdf_file and pdf_file.filename:
        pdf_bytes = await pdf_file.read()

    if image_file and image_file.filename:
        image_bytes = await image_file.read()
        if image_file.content_type:
            mime_type = image_file.content_type

    clean_text = raw_text.strip() if raw_text else None

    if not clean_text and not pdf_bytes and not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Text, PDF ya image provide karein."
        )

    try:
        topics = extract_topics_from_sources(
            raw_text=clean_text,
            pdf_bytes=pdf_bytes,
            image_bytes=image_bytes,
            image_mime_type=mime_type
        )

        STORE["preview_topics"] = topics
        STORE["topics"] = []
        STORE["calendar"] = {}
        STORE["plan_created"] = False
        STORE["start_date"] = None
        STORE["day_activation"] = {}
        STORE["backlog_processed_dates"] = set()
        STORE["config"] = create_default_config()

        return topics

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Extraction error: {str(e)}"
        )


# =====================================================
# 19. TOPIC ARRANGEMENT API
# =====================================================

@app.post("/topics/arrange", response_model=ArrangeTopicsResponse)
def arrange_topics(
    payload: Optional[ArrangeTopicsRequest] = None,
    mode: Optional[PriorityMode] = Query(default=None)
):
    effective_mode = (
        payload.mode
        if payload
        else (mode or STORE["config"].priority_mode)
    )

    effective_updated_topics = (
        payload.updated_topics
        if payload and payload.updated_topics is not None
        else None
    )

    effective_priorities = (
        payload.topic_priorities
        if payload
        else None
    )

    topics = (
        effective_updated_topics
        if effective_updated_topics is not None
        else (STORE["topics"] if STORE["plan_created"] else STORE["preview_topics"])
    )

    try:
        arranged = arrange_topics_with_ai(
            topics,
            effective_mode,
            topic_priorities=effective_priorities
        )

        STORE["config"].priority_mode = effective_mode
        updated_schedule = None

        if STORE["plan_created"]:
            STORE["topics"] = arranged
            cfg = STORE["config"]
            start = STORE["start_date"] or date.today()
            days = ensure_calendar_days(
                start,
                cfg.deadline,
                STORE["calendar"],
                default_hours=cfg.daily_available_hours,
                default_start_time=cfg.default_start_time
            )
            updated_schedule = build_schedule(STORE["topics"], days, cfg)
        else:
            STORE["preview_topics"] = arranged

        return ArrangeTopicsResponse(
            topics=arranged,
            updated_schedule=updated_schedule
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Arrange error: {str(e)}"
        )


# =====================================================
# 20. UPDATE TOPIC STATUS
# =====================================================

@app.post("/topics/{topic_id}/status", response_model=TopicItem)
def update_topic_status(
    topic_id: str,
    status: TopicStatus = Query(...)
):
    if not STORE["plan_created"]:
        raise HTTPException(
            status_code=400,
            detail="First Generate Plan."
        )

    for topic in STORE["topics"]:
        if topic.id == topic_id:
            topic.status = status
            return topic

    raise HTTPException(
        status_code=404,
        detail="Topic not found."
    )


# =====================================================
# 21. MARK CALENDAR DAY
# =====================================================

@app.post("/calendar/mark-day", response_model=CalendarDayRule)
def mark_calendar_day(rule: CalendarDayRule):
    if not STORE["plan_created"]:
        raise HTTPException(
            status_code=400,
            detail="Please generate the study plan first."
        )

    cfg = STORE["config"]
    if rule.day_date > cfg.deadline:
        raise HTTPException(
            status_code=400,
            detail="The day cannot be after the deadline."
        )

    rule.start_time = normalize_hhmm(rule.start_time, cfg.default_start_time)
    STORE["calendar"][rule.day_date] = rule
    return rule


# =====================================================
# 22. CALENDAR OVERVIEW API
# =====================================================

@app.get("/calendar/overview", response_model=List[CalendarDayOverviewItem])
def get_calendar_overview(start_date: date):
    if not STORE["plan_created"]:
        return []

    cfg = STORE["config"]
    if start_date > cfg.deadline:
        return []

    process_automatic_backlog()
    days = ensure_calendar_days(
        start_date,
        cfg.deadline,
        STORE["calendar"],
        default_hours=cfg.daily_available_hours,
        default_start_time=cfg.default_start_time
    )
    schedule = build_schedule(STORE["topics"], days, cfg)
    return build_calendar_overview(days, schedule.blocks, cfg.default_start_time)


# =====================================================
# 23. PROGRESS SUMMARY API
# =====================================================

@app.get("/progress/summary", response_model=ProgressSummaryResponse)
def get_progress_summary(start_date: date):
    if not STORE["plan_created"]:
        return empty_progress_summary()

    process_automatic_backlog()
    cfg = STORE["config"]
    days = ensure_calendar_days(
        start_date,
        cfg.deadline,
        STORE["calendar"],
        default_hours=cfg.daily_available_hours,
        default_start_time=cfg.default_start_time
    )
    schedule = build_schedule(STORE["topics"], days, cfg)
    return build_progress_summary(STORE["topics"], schedule, cfg)


# =====================================================
# 24. GENERATE SCHEDULE API
# =====================================================

@app.post("/schedule/generate", response_model=ScheduleResponse)
def generate_schedule(
    start_date: date = Query(...),
    config: Optional[PlanConfig] = None
):
    if not STORE["preview_topics"] and not STORE["topics"]:
        raise HTTPException(
            status_code=400,
            detail="Pehle syllabus topics extract karein."
        )

    if config:
        config.default_start_time = normalize_hhmm(config.default_start_time)
        STORE["config"] = config

    cfg = STORE["config"]
    if cfg.deadline < start_date:
        raise HTTPException(
            status_code=400,
            detail="Deadline start date se pehle nahi ho sakti."
        )

    if not STORE["plan_created"]:
        STORE["topics"] = [
            topic.model_copy(deep=True)
            for topic in STORE["preview_topics"]
        ]
        STORE["plan_created"] = True
        STORE["day_activation"] = {}
        STORE["backlog_processed_dates"] = set()
    elif STORE["preview_topics"]:
        STORE["topics"] = [
            topic.model_copy(deep=True)
            for topic in STORE["preview_topics"]
        ]

    STORE["start_date"] = start_date

    current_dt = start_date
    while current_dt <= cfg.deadline:
        if current_dt in STORE["calendar"]:
            STORE["calendar"][current_dt].start_time = cfg.default_start_time
        else:
            is_weekend = current_dt.weekday() >= 5
            STORE["calendar"][current_dt] = CalendarDayRule(
                day_date=current_dt,
                state=(DayState.BACKLOG_DAY if is_weekend else DayState.PLAN_DAY),
                available_hours=cfg.daily_available_hours,
                start_time=cfg.default_start_time
            )
        current_dt += timedelta(days=1)

    if start_date <= date.today() <= cfg.deadline:
        if date.today() not in STORE["day_activation"]:
            STORE["day_activation"][date.today()] = datetime.now()

    days = ensure_calendar_days(
        start_date,
        cfg.deadline,
        STORE["calendar"],
        default_hours=cfg.daily_available_hours,
        default_start_time=cfg.default_start_time
    )

    return build_schedule(STORE["topics"], days, cfg)


# =====================================================
# 25. DAY CHANGE API
# =====================================================

@app.post("/schedule/day-change", response_model=DayScheduleChangeResponse)
def handle_day_change(req: DayScheduleChangeRequest):
    if not STORE["plan_created"]:
        raise HTTPException(
            status_code=400,
            detail="Pehle study plan generate karein."
        )

    cfg = STORE["config"]
    cal = STORE["calendar"]

    if req.target_date > cfg.deadline:
        raise HTTPException(
            status_code=400,
            detail="Target date deadline ke baad hai."
        )

    existing_rule = cal.get(
        req.target_date,
        CalendarDayRule(
            day_date=req.target_date,
            state=DayState.PLAN_DAY,
            available_hours=cfg.daily_available_hours,
            start_time=cfg.default_start_time
        )
    )

    existing_rule.available_hours = req.new_available_hours
    if req.new_start_time:
        existing_rule.start_time = normalize_hhmm(req.new_start_time, cfg.default_start_time)
    if req.new_window:
        existing_rule.preferred_window = req.new_window

    cal[req.target_date] = existing_rule

    for topic in STORE["topics"]:
        if topic.id in req.completed_topic_ids:
            topic.status = TopicStatus.DONE

    if req.apply_time_to_future_and_rearrange is None:
        return DayScheduleChangeResponse(
            needs_confirmation=True,
            prompt_message=(
                f"{req.target_date} ka schedule change hua hai. "
                f"Kya future PLAN_DAY slots mein bhi "
                f"{req.new_available_hours} hours apply karke "
                f"rearrange karna hai?"
            )
        )

    if req.apply_time_to_future_and_rearrange:
        for d_date, rule in cal.items():
            if d_date > req.target_date and rule.state == DayState.PLAN_DAY:
                rule.available_hours = req.new_available_hours
                if req.new_start_time:
                    rule.start_time = normalize_hhmm(req.new_start_time, cfg.default_start_time)
        cfg.daily_available_hours = req.new_available_hours
        if req.new_start_time:
            cfg.default_start_time = normalize_hhmm(req.new_start_time, cfg.default_start_time)

    days = ensure_calendar_days(
        req.target_date,
        cfg.deadline,
        cal,
        default_hours=cfg.daily_available_hours,
        default_start_time=cfg.default_start_time
    )

    updated = build_schedule(STORE["topics"], days, cfg)

    return DayScheduleChangeResponse(
        needs_confirmation=False,
        updated_schedule=updated
    )


# =====================================================
# 26. BACKLOG API
# =====================================================

@app.get("/backlog")
def get_backlog():
    if not STORE["plan_created"]:
        return {"count": 0, "topics": []}

    process_automatic_backlog()

    backlog = [
        topic
        for topic in STORE["topics"]
        if topic.status == TopicStatus.BACKLOG
    ]

    return {
        "count": len(backlog),
        "topics": [topic.model_dump(mode="json") for topic in backlog]
    }


# =====================================================
# 27. BACKLOG TIMER STATUS API
# =====================================================

@app.get("/backlog/timer")
def get_backlog_timer():
    today = date.today()
    activation = STORE["day_activation"].get(today)
    elapsed = 0

    if activation:
        elapsed = max(0, int((datetime.now() - activation).total_seconds()))

    remaining = max(0, BACKLOG_DELAY_MINUTES * 60 - elapsed)

    return {
        "date": str(today),
        "timer_active": activation is not None,
        "configured_minutes": BACKLOG_DELAY_MINUTES,
        "elapsed_seconds": elapsed,
        "remaining_seconds": remaining,
        "processed": (today in STORE["backlog_processed_dates"])
    }


# =====================================================
# 28. RESET PLAN API
# =====================================================

@app.post("/plan/reset")
def reset_plan():
    global STORE
    STORE = create_fresh_store()

    return {
        "status": "success",
        "message": "Study plan successfully reset.",
        "plan_created": False,
        "total_topics": 0,
        "completed_topics": 0,
        "pending_topics": 0,
        "backlog_topics": 0,
        "total_study_hours": 0,
        "completed_hours": 0,
        "remaining_hours": 0,
        "calendar": [],
        "progress": []
    }


# =====================================================
# 29. HEALTH CHECK API
# =====================================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "backend": "running",
        "plan_created": STORE["plan_created"],
        "backlog_timer_minutes": BACKLOG_DELAY_MINUTES,
        "daily_available_hours": STORE["config"].daily_available_hours
    }


# =====================================================
# 30. GET ALL TOPICS
# =====================================================

@app.get("/topics", response_model=List[TopicItem])
def get_topics():
    if not STORE["plan_created"]:
        return []

    process_automatic_backlog()
    return STORE["topics"]
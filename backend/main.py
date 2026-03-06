import sys
import io
import asyncio
import os
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger

# Force UTF-8 encoding for Windows console to prevent crashes with emojis
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.dependencies import init_dependencies, get_system_monitor, get_aria_core
from aria.logger import setup_logger
logger = setup_logger(__name__)

from backend.routers import chat, voice, music, system, notion, general_new, dashboard, websocket

# ---------------------------------------------------------------------------
# Scheduled Jobs (run by APScheduler)
# ---------------------------------------------------------------------------
async def _job_health_monitor():
    """Checks system health every 60 seconds and alerts via TTS if thresholds are breached."""
    try:
        monitor = get_system_monitor()
        aria = get_aria_core()
        if monitor and aria:
            alerts = monitor.check_health()
            for alert in alerts:
                logger.warning(f"Health Alert: {alert}")
                aria.tts_manager.speak(alert)
    except Exception as e:
        logger.error(f"Health Monitor Job Error: {e}")


async def _job_scheduler_ping():
    """Placeholder for future scheduled tasks (calendar reminders, briefings, etc.)."""
    # Add your periodic tasks here:
    # e.g., await aria.proactive_manager.check_calendar()
    pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    init_dependencies()

    # Start APScheduler
    scheduler = AsyncIOScheduler()
    scheduler.add_job(
        _job_health_monitor,
        trigger=IntervalTrigger(seconds=60),
        id="health_monitor",
        name="System Health Monitor",
        replace_existing=True,
        max_instances=1,
    )
    scheduler.add_job(
        _job_scheduler_ping,
        trigger=IntervalTrigger(seconds=60),
        id="scheduler_ping",
        name="Background Scheduler",
        replace_existing=True,
        max_instances=1,
    )
    scheduler.start()
    logger.info(f"APScheduler started with {len(scheduler.get_jobs())} jobs.")

    yield

    # Shutdown
    scheduler.shutdown(wait=False)
    logger.info("APScheduler stopped.")

    # Clean up Aria resources
    aria = get_aria_core()
    if aria:
        if aria.wake_word_listener:
            aria.wake_word_listener.stop()
        if aria.tts_manager:
            aria.tts_manager.stop()

app = FastAPI(lifespan=lifespan)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(general_new.router)
app.include_router(chat.router)
app.include_router(voice.router)
app.include_router(music.router)
app.include_router(system.router)
app.include_router(notion.router)
app.include_router(dashboard.router)
app.include_router(websocket.router)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

from fastapi import APIRouter, HTTPException, Depends
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.dependencies import get_aria_core
from aria.aria_core import AriaCore

router = APIRouter()

@router.get("/notifications")
def get_notifications(aria: AriaCore = Depends(get_aria_core)):
    """
    Returns a list of notifications (e.g., unread emails, calendar events).
    """
    import ssl
    import logging
    _log = logging.getLogger("aria.dashboard")

    try:
        notifications = []

        # 1. Check Emails
        if aria.email and aria.email.service:
            import time
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    results = aria.email.service.users().messages().list(
                        userId='me', labelIds=['UNREAD'], maxResults=5
                    ).execute()
                    messages = results.get('messages', [])
                    for msg in messages:
                        notifications.append({
                            "id": msg['id'],
                            "title": "New Email",
                            "message": "You have an unread email.",
                            "type": "email"
                        })
                    break  # Success, exit retry loop
                except ssl.SSLError as ssl_err:
                    # SSL errors (e.g. proxy stripping HTTPS) cannot be fixed by retrying.
                    # Log once at WARNING level and skip email notifications entirely.
                    _log.warning("Email SSL error (check proxy/network settings): %s", ssl_err)
                    break  # Do NOT retry — it will never succeed until the environment is fixed
                except Exception as e:
                    if attempt < max_retries - 1:
                        time.sleep(1)
                    else:
                        _log.warning("Email notifications unavailable after %d attempts: %s", max_retries, e)

        # 2. Check Calendar (Upcoming events)
        # aria.calendar.get_upcoming_events() returns a string.
        # We might need to add a method to CalendarManager to return raw events.

        # 3. Get System/Proactive Notifications
        if aria.notification_manager:
            system_notifications = aria.notification_manager.get_notifications()
            notifications.extend(system_notifications)

        return {"status": "success", "notifications": notifications}
    except Exception as e:
        _log.error("Error getting notifications: %s", e)
        return {"status": "error", "message": str(e), "notifications": []}

@router.get("/briefing")
def get_briefing(aria: AriaCore = Depends(get_aria_core)):
    """
    Returns the daily briefing content.
    """
    try:
        # We can reuse the greeting service logic but force a full briefing
        # or just ask the LLM for a summary.
        # Let's use the greeting service if it has a method for it.
        # aria.greeting_service.get_greeting() returns a string.
        
        briefing_text = aria.greeting_service.get_greeting()
        
        return {"status": "success", "briefing": briefing_text}
    except Exception as e:
        return {"status": "error", "message": str(e)}

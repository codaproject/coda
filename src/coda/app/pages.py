"""Pages of the case-based interface, served under /app.

These pages are built beside the single-page interface at ``/``, which
stays as it is until they can replace it. A page here only renders a
template. The scripts of the page read the data through the same API as
the interface at ``/``.
"""

import os

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, RedirectResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape

from coda import get_version_label
from coda.config import settings

here = os.path.dirname(os.path.abspath(__file__))

# UI languages written right to left
RTL_LANGUAGES = ("ar",)

templates = Environment(
    loader=FileSystemLoader(os.path.join(here, "templates")),
    autoescape=select_autoescape(["html"]),
)

router = APIRouter(prefix="/app", include_in_schema=False)


def page_context() -> dict:
    """Return the deployment settings every page is rendered with."""
    language = settings.app.ui_language
    return {
        "language": language,
        "direction": "rtl" if language in RTL_LANGUAGES else "ltr",
        "show_cod_result": bool(settings.app.get("show_cod_result", True)),
        # Consent given in the interface at / counts only for this version
        "consent_version": settings.app.onboarding_notice.version,
        "version": " · ".join(filter(None, [
            get_version_label(), settings.site, settings.usecase])),
    }


def render_page(name: str, **context) -> HTMLResponse:
    template = templates.get_template(f"app/{name}.html")
    return HTMLResponse(template.render(**page_context(), **context))


@router.get("")
@router.get("/")
async def app_home() -> RedirectResponse:
    return RedirectResponse("/app/cases")


@router.get("/cases")
async def cases_page() -> HTMLResponse:
    """The list of stored cases."""
    return render_page("cases")


@router.get("/cases/{case_id}")
async def case_page(case_id: str) -> HTMLResponse:
    """The overview of one stored case. The page reports a case that does
    not exist, since it is the page that reads the case."""
    return render_page("case", case_id=case_id)

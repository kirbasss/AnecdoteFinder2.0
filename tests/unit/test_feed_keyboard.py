from __future__ import annotations

from bot.callbacks.feed import FeedCallback
from bot.keyboards.feed import ACTION_NEXT, ACTION_NOOP, ACTION_SHOW, build_feed_keyboard
from db.models import FeedSessionType, InteractionEventType
from services.feed import FeedPage


def test_feed_keyboard_disables_previous_on_first_item() -> None:
    page = FeedPage(
        session_id=7,
        session_type=FeedSessionType.SEARCH,
        title="Search",
        query="work",
        source_joke_id=None,
        joke_id=1,
        joke_text="Joke",
        score=None,
        item_index=0,
        item_count=10,
        absolute_position=1,
        can_go_previous=False,
        can_go_next=True,
        can_load_next=False,
    )

    keyboard = build_feed_keyboard(page)
    previous_button = keyboard.inline_keyboard[1][0]
    next_button = keyboard.inline_keyboard[1][2]

    previous_callback = FeedCallback.unpack(previous_button.callback_data or "")
    next_callback = FeedCallback.unpack(next_button.callback_data or "")

    assert previous_callback.action == ACTION_NOOP
    assert next_callback.action == ACTION_SHOW
    assert next_callback.item_index == 1


def test_feed_keyboard_shows_next_page_button_on_last_full_page_item() -> None:
    page = FeedPage(
        session_id=7,
        session_type=FeedSessionType.SEARCH,
        title="Search",
        query="work",
        source_joke_id=None,
        joke_id=10,
        joke_text="Joke",
        score=None,
        item_index=9,
        item_count=10,
        absolute_position=10,
        can_go_previous=True,
        can_go_next=False,
        can_load_next=True,
    )

    keyboard = build_feed_keyboard(page)
    next_page_button = keyboard.inline_keyboard[1][2]
    callback = FeedCallback.unpack(next_page_button.callback_data or "")

    assert next_page_button.text == "Следующие 10"
    assert callback.action == ACTION_NEXT
    assert callback.item_index == page.item_index
    assert all(
        button.text != "➡️ Следующие 10"
        and button.text != "Следующие 10"
        for row in keyboard.inline_keyboard[2:]
        for button in row
    )


def test_feed_keyboard_marks_current_feedback() -> None:
    page = FeedPage(
        session_id=7,
        session_type=FeedSessionType.SEARCH,
        title="Search",
        query="work",
        source_joke_id=None,
        joke_id=10,
        joke_text="Joke",
        score=None,
        item_index=0,
        item_count=1,
        absolute_position=1,
        can_go_previous=False,
        can_go_next=False,
        can_load_next=False,
        current_feedback=InteractionEventType.LIKE,
    )

    keyboard = build_feed_keyboard(page)

    assert keyboard.inline_keyboard[0][0].text == "Нравится ✅"
    assert keyboard.inline_keyboard[0][0].callback_data == "fb:CLEAR_LIKE:7:0"
    assert keyboard.inline_keyboard[0][1].text == "Не нравится"


def test_feed_keyboard_for_liked_collection_hides_feedback_and_shows_collection_search() -> None:
    page = FeedPage(
        session_id=7,
        session_type=FeedSessionType.LIKED,
        title="Liked",
        query=None,
        source_joke_id=None,
        joke_id=10,
        joke_text="Joke",
        score=None,
        item_index=0,
        item_count=10,
        absolute_position=1,
        can_go_previous=False,
        can_go_next=True,
        can_load_next=False,
        total_count=128,
        current_feedback=InteractionEventType.LIKE,
    )

    keyboard = build_feed_keyboard(page)

    assert keyboard.inline_keyboard[0][1].text == "1 / 128"
    assert keyboard.inline_keyboard[1][0].text == "Искать среди понравившихся"
    assert keyboard.inline_keyboard[-1][0].text == "Снять оценку"

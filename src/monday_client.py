"""Monday.com GraphQL v2 client.

Fetches an entire board's items, paging through `items_page` /
`next_items_page` until the cursor is exhausted, and normalizes each item
into a flat {column_title: text_value} dict.
"""

import os
import sys

import requests
from tenacity import retry, stop_after_attempt, wait_fixed, retry_if_exception_type

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

FIRST_PAGE_QUERY = """
query ($boardId: [ID!], $limit: Int) {
  boards(ids: $boardId) {
    name
    columns {
      id
      title
    }
    items_page(limit: $limit) {
      cursor
      items {
        name
        column_values {
          id
          text
        }
      }
    }
  }
}
"""

NEXT_PAGE_QUERY = """
query ($cursor: String!, $limit: Int) {
  next_items_page(cursor: $cursor, limit: $limit) {
    cursor
    items {
      name
      column_values {
        id
        text
      }
    }
  }
}
"""

PAGE_SIZE = 100


@retry(
    stop=stop_after_attempt(config.MAX_RETRIES),
    wait=wait_fixed(config.RETRY_BACKOFF_SECONDS),
    retry=retry_if_exception_type(requests.exceptions.RequestException),
    reraise=True,
)
def _post_graphql(query: str, variables: dict, token: str) -> dict:
    response = requests.post(
        config.MONDAY_API_URL,
        json={"query": query, "variables": variables},
        headers={
            "Authorization": token,
            "API-Version": config.MONDAY_API_VERSION,
            "Content-Type": "application/json",
        },
        timeout=config.REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    if "errors" in payload:
        raise RuntimeError(f"Monday GraphQL error: {payload['errors']}")
    return payload["data"]


def _row_from_item(item: dict, column_titles: dict) -> dict:
    row = {"Name": item.get("name", "")}
    for cv in item.get("column_values", []):
        title = column_titles.get(cv["id"], cv["id"])
        row[title] = cv.get("text") or ""
    return row


def fetch_board(board_id: int, token: str) -> tuple[list[dict], str]:
    """Fetch every item on a Monday board.

    Returns (rows, board_name) where rows is a list of
    {column_title: text_value} dicts, one per item.
    """
    data = _post_graphql(
        FIRST_PAGE_QUERY,
        {"boardId": [str(board_id)], "limit": PAGE_SIZE},
        token,
    )
    boards = data.get("boards") or []
    if not boards:
        raise ValueError(f"Board {board_id} not found or not accessible with this token.")

    board = boards[0]
    board_name = board["name"]
    column_titles = {col["id"]: col["title"] for col in board["columns"]}

    items_page = board["items_page"]
    rows = [_row_from_item(item, column_titles) for item in items_page["items"]]
    cursor = items_page["cursor"]

    while cursor:
        data = _post_graphql(NEXT_PAGE_QUERY, {"cursor": cursor, "limit": PAGE_SIZE}, token)
        next_page = data["next_items_page"]
        rows.extend(_row_from_item(item, column_titles) for item in next_page["items"])
        cursor = next_page["cursor"]

    return rows, board_name


if __name__ == "__main__":
    api_token = config.get_monday_api_key()

    for label, board_id in (
        ("Work Orders", config.BOARD_ID_WORK_ORDERS),
        ("Deals", config.BOARD_ID_DEALS),
    ):
        rows, board_name = fetch_board(board_id, api_token)
        print(f"{label} [{board_id}] -> board name: {board_name!r}, rows: {len(rows)}")

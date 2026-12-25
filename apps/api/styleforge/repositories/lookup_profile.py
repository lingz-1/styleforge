"""Materialize reusable field evidence from authoritative catalog rows."""

import json
from styleforge.services.lookup_attributes import fuse
from styleforge.services.catalog_attributes import parse_attributes_json

PROFILE_VERSION = 2


def project(row):
    return fuse(
        row["name"],
        row["color"],
        parse_attributes_json(row["attributes_json"]),
        json.loads(row["features_json"] or "[]"),
        description=row.get("description") or "",
    )


def read_profile(row):
    obj = (
        parse_attributes_json(row["lookup_profile_json"])
        if "lookup_profile_json" in row.keys()
        else {}
    )
    return (
        obj["fields"]
        if obj.get("version") == PROFILE_VERSION and isinstance(obj.get("fields"), dict)
        else project(row)
    )


def refresh_profiles(connection, item_ids):
    ids = sorted(set(item_ids))
    for pos in range(0, len(ids), 500):
        rows = connection.execute(
            "SELECT item_id,name,color,description,attributes_json,features_json FROM catalog_items "
            "WHERE item_id=ANY(%s) ORDER BY item_id FOR UPDATE",
            (ids[pos : pos + 500],),
        ).fetchall()
        if rows:
            connection.executemany(
                "UPDATE catalog_items SET lookup_profile_json=%s WHERE item_id=%s",
                [
                    (
                        json.dumps({"version": PROFILE_VERSION, "fields": project(row)}, ensure_ascii=False),
                        row["item_id"],
                    )
                    for row in rows
                ],
            )

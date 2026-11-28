"""Format-9 Root coordinates for an exact append-only regional depth."""
from .basic_ternary_layout import MAX_SAFE_INTEGER
from .connected_regions import connected_depth_region
from .mini_connected_layout import is_mini_connected_digest


FIELD = "depthGrowth"
FORMAT = "omni-mini-connected-depth-growth"
_ENTRY = {"regionIndex", "parentRootSha256", "retainedLayers", "currentLayers"}


def _coordinates(value):
    if (not is_mini_connected_digest(value["parentRootSha256"])
            or any(type(value[key]) is not int or not 0 <= value[key] <= MAX_SAFE_INTEGER
                   for key in ("regionIndex", "retainedLayers", "currentLayers"))
            or value["currentLayers"] <= value["retainedLayers"]):
        raise ValueError("Connected Mini depth growth has invalid Root append coordinates")


def checked_mini_connected_depth_growth(value):
    header = {"format", "version"}
    if type(value) is not dict or value.get("format") != FORMAT or type(value.get("version")) is not int:
        raise ValueError("Connected Mini depth growth has invalid Root append coordinates")
    if value["version"] == 1 and set(value) == header | _ENTRY:
        _coordinates(value)
        return value
    if (value["version"] != 2 or set(value) != header | {"regions"} or type(value["regions"]) is not list
            or not value["regions"] or any(type(item) is not dict or set(item) != _ENTRY for item in value["regions"])):
        raise ValueError("Connected Mini depth growth has invalid Root append coordinates")
    for entry in value["regions"]:
        _coordinates(entry)
    indices = [item["regionIndex"] for item in value["regions"]]
    if indices != sorted(set(indices)):
        raise ValueError("Connected Mini grouped depth frontier repeats or reorders a region")
    return value


def mini_connected_depth_frontier(value, parents, retained, *, grouped=False):
    if len(parents) != len(retained) or len(parents) < 2:
        raise ValueError("Connected Mini depth needs its authenticated retained regions")
    if value is None:
        return retained
    checked_mini_connected_depth_growth(value)
    if value["version"] == 2:
        if grouped is not True:
            raise ValueError("Connected Mini multiple depth frontiers require its grouped merge architecture")
        selected = list(retained)
        for entry in value["regions"]:
            index = entry["regionIndex"]
            if index >= len(parents) or entry["parentRootSha256"] != parents[index] or entry["retainedLayers"] != retained[index]:
                raise ValueError("Connected Mini grouped depth frontier changed an actual retained ancestor")
            selected[index] = entry["currentLayers"]
        return tuple(selected)
    index = connected_depth_region(retained)
    if (value["regionIndex"] != index or value["parentRootSha256"] != parents[index]
            or value["retainedLayers"] != retained[index]):
        raise ValueError("Connected Mini depth growth disagrees with its deepest retained parent")
    return tuple(value["currentLayers"] if i == index else layers for i, layers in enumerate(retained))


def advance_mini_connected_depth_growth(before, parents, retained, additions, *, grouped=False):
    current = mini_connected_depth_frontier(before, parents, retained, grouped=grouped)
    if type(additions) is not int or additions < 1:
        raise ValueError("Connected Mini depth additions must be a positive integer")
    index = connected_depth_region(current)
    selected = {"regionIndex": index, "parentRootSha256": parents[index], "retainedLayers": retained[index],
        "currentLayers": current[index] + additions}
    if grouped:
        if before is None:
            regions = {}
        elif before["version"] == 1:
            regions = {before["regionIndex"]: {key: before[key] for key in _ENTRY}}
        else:
            regions = {item["regionIndex"]: item for item in before["regions"]}
        regions[index] = selected
        return checked_mini_connected_depth_growth({"format": FORMAT, "version": 2, "regions": [regions[i] for i in sorted(regions)]})
    return checked_mini_connected_depth_growth({"format": FORMAT, "version": 1, **selected})

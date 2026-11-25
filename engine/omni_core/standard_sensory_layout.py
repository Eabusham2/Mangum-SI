"""Pure native16 layout for Standard's shared sensory-feedback projections."""
_MAX = (1 << 53) - 1


def _integer(value, label):
    if type(value) is not int or not 1 <= value <= _MAX:
        raise ValueError("Standard sensory " + label + " must be a positive exact safe integer")
    return value


def standard_sensory_layout(width, channels):
    _integer(width, "width"); _integer(channels, "channel count")
    result = []
    def linear(name, inputs, outputs):
        _integer(inputs, "input width"); _integer(outputs, "output width")
        result.append({"name": name, "inputFeatures": inputs, "outputFeatures": outputs, "biasColumns": outputs})
    for modality in ("vision", "image", "audio", "video"):
        inputs = channels * (2 if modality == "vision" else 1) + 4
        linear(modality + "_spatial", inputs, width)
        linear(modality + "_salience", inputs, 1)
    linear("concept_feedback", 2 * width, width)
    linear("sensory_prediction", width, width)
    return tuple(result)


def standard_sensory_inventory(width, channels):
    result = {name: 0 for name in ("owners", "logicalContacts", "packedSignBytes", "connectionStateBytes",
        "packedLearnedStateBytes", "rowResistanceBytes", "gainAndRateBytes", "parallelTopologyControlBytes",
        "autogradTriggerBytes", "metadataReserveBytes", "maximumProjectionBytes", "maximumUpdateScratchBytes")}
    for spec in standard_sensory_layout(width, channels):
        rows, inputs, bias = spec["outputFeatures"], spec["inputFeatures"], spec["biasColumns"]
        contacts, signs = rows * inputs + bias, rows * ((inputs + 3) // 4) + (bias + 3) // 4
        result["owners"] += 1
        result["logicalContacts"] += contacts; result["packedSignBytes"] += signs
        result["connectionStateBytes"] += contacts; result["packedLearnedStateBytes"] += signs + contacts
        result["rowResistanceBytes"] += rows + 1; result["gainAndRateBytes"] += 8
        result["parallelTopologyControlBytes"] += 8; result["autogradTriggerBytes"] += 4
        result["metadataReserveBytes"] += 16384
        result["maximumProjectionBytes"] = max(result["maximumProjectionBytes"], signs + contacts + rows + 1 + 20)
        result["maximumUpdateScratchBytes"] = max(result["maximumUpdateScratchBytes"],
            min(64, rows) * ((inputs + 3) // 4 * 4) * 256, (bias + 3) // 4 * 4 * 256)
    if any(value > _MAX for value in result.values()):
        raise ValueError("Standard sensory inventory exceeds exact safe integer accounting")
    return result


__all__ = ["standard_sensory_layout", "standard_sensory_inventory"]

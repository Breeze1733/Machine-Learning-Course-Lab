import torch.nn.functional as F


def multitask_loss(logits, boxes, points, labels, box_targets, point_targets):
    # Part faces (-1) train only the box head and landmark crops (-2) only the point head.
    classification = labels >= 0
    regression = (labels == 1) | (labels == -1)
    classification_loss = F.cross_entropy(logits, labels.clamp_min(0), reduction="none")
    box_loss = (boxes - box_targets).square().mean(dim=1)
    loss = (classification_loss * classification).sum() / classification.sum().clamp_min(1)
    loss += 0.5 * (box_loss * regression).sum() / regression.sum().clamp_min(1)
    if points is None:
        return loss, classification, None, None

    landmark = labels == -2
    difference = points.float().reshape(-1, 5, 2) - point_targets
    point_loss = difference.square().mean(dim=(1, 2))
    loss += (point_loss * landmark).sum() / landmark.sum().clamp_min(1)
    return loss, classification, landmark, difference

"""Window coverage independent of any tensor framework."""


def window_starts(width, window, stride):
    if min(width, window, stride) <= 0 or width < window or stride > window:
        raise ValueError("Require width >= window >= stride > 0.")
    starts = list(range(0, width - window + 1, stride))
    if starts[-1] != width - window:
        starts.append(width - window)
    return starts


def segment_left(index, count=16, width=1024):
    if not 0 <= index < count:
        raise ValueError("Segment index is outside the story.")
    return (count - 1 - index) * width

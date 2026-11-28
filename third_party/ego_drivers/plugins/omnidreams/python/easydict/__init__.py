"""Small vendored EasyDict-compatible mapping used by DriveWAM configs."""

class EasyDict(dict):
    def __init__(self, mapping=None, **kwargs):
        super().__init__()
        if mapping is not None:
            self.update(mapping)
        if kwargs:
            self.update(kwargs)

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value

    def update(self, mapping=None, **kwargs):
        items = {}
        if mapping is not None:
            items.update(dict(mapping))
        items.update(kwargs)
        for key, value in items.items():
            if isinstance(value, dict) and not isinstance(value, EasyDict):
                value = EasyDict(value)
            super().__setitem__(key, value)


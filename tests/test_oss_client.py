import io
from collections import namedtuple

from services.oss_client import OSSClient

_Obj = namedtuple("_Obj", ["key"])


class _ListResult:
    def __init__(self, keys):
        self.object_list = [_Obj(key=k) for k in keys]


class FakeBucket:
    def __init__(self):
        self.store = {}

    def put_object(self, key, data):
        self.store[key] = data

    def get_object(self, key):
        data = self.store.get(key)
        return None if data is None else io.BytesIO(data)

    def object_exists(self, key):
        return key in self.store

    def delete_object(self, key):
        self.store.pop(key, None)

    def list_objects(self, prefix=""):
        return _ListResult([k for k in self.store if k.startswith(prefix)])


def make():
    return OSSClient(bucket=FakeBucket())


def test_put_and_get():
    c = make()
    c.put_object("a/b.md", b"hello")
    assert c.get_object("a/b.md") == b"hello"


def test_get_missing_returns_none():
    assert make().get_object("nope.md") is None


def test_exists():
    c = make()
    c.put_object("x.md", b"")
    assert c.exists("x.md") is True
    assert c.exists("y.md") is False


def test_delete():
    c = make()
    c.put_object("x.md", b"")
    c.delete_object("x.md")
    assert c.exists("x.md") is False


def test_list():
    c = make()
    c.put_object("schedule/2026-06.md", b"")
    c.put_object("schedule/2026-07.md", b"")
    assert sorted(c.list_objects("schedule/")) == ["schedule/2026-06.md", "schedule/2026-07.md"]

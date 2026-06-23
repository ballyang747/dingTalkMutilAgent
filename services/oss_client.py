import logging

logger = logging.getLogger(__name__)


class OSSClient:
    def __init__(self, bucket=None):
        self._bucket = bucket

    @classmethod
    def from_settings(cls, settings):
        try:
            import oss2
            auth = oss2.Auth(settings.oss_access_key_id, settings.oss_access_key_secret)
            bucket = oss2.Bucket(auth, settings.oss_endpoint, settings.oss_bucket)
            return cls(bucket=bucket)
        except Exception as e:
            logger.warning("OSS init failed: %s", e)
            return cls(bucket=None)

    @property
    def available(self) -> bool:
        return self._bucket is not None

    def put_object(self, key: str, data: bytes) -> None:
        self._bucket.put_object(key, data)

    def get_object(self, key: str) -> bytes | None:
        if not self.exists(key):
            return None
        obj = self._bucket.get_object(key)
        # Real oss2 returns a streaming GetObjectResult with .read();
        # injected test doubles may return bytes directly.
        if hasattr(obj, "read"):
            return obj.read()
        return obj

    def exists(self, key: str) -> bool:
        return self._bucket.object_exists(key)

    def delete_object(self, key: str) -> None:
        self._bucket.delete_object(key)

    def list_objects(self, prefix: str = "") -> list[str]:
        result = self._bucket.list_objects(prefix=prefix)
        # Real oss2 returns a ListObjectsResult with .object_list (each .key);
        # injected test doubles may return a plain list of key strings.
        if hasattr(result, "object_list"):
            return [o.key for o in result.object_list]
        return list(result)

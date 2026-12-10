"""In-memory registry of output profiles."""

from collections.abc import Iterable

from lookpress.core.domain.output_profile import OutputProfile


class ProfileRegistry:
    def __init__(self, profiles: Iterable[OutputProfile] = ()) -> None:
        self._profiles: dict[str, OutputProfile] = {}
        for profile in profiles:
            if profile.id in self._profiles:
                raise ValueError(f"duplicate output profile id: {profile.id}")
            self._profiles[profile.id] = profile

    def ids(self) -> list[str]:
        return sorted(self._profiles)

    def get(self, profile_id: str) -> OutputProfile:
        try:
            return self._profiles[profile_id]
        except KeyError:
            raise KeyError(f"unknown output profile: {profile_id}") from None

    def by_module(self, module: str) -> list[OutputProfile]:
        return [self._profiles[i] for i in self.ids() if self._profiles[i].module == module]

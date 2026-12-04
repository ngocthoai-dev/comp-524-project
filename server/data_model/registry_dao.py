import json
import os
import datetime


ACTIVE_VERSION = "active_version"
VERSIONS = "versions"
HISTORY = "history"


# "model_1.0.0": {
# 	"path": "base_model.pth",
# 	"created_at": "2024-06-01T12:00:00Z",
# 	"description": "Initial version of the base model."
# }

class RegistryDAO:
    def __init__(self, registry_path):
        self.registry_path = registry_path

        self.registry = None

        self._load_registry()

    def _load_registry(self):
        if not os.path.exists(self.registry_path):
            self.registry = {}
            self._save_registry()
        else:
            try:
                with open(self.registry_path, "r") as f:
                    self.registry = json.load(f)
            except json.JSONDecodeError:
                self.registry = {}
                self._save_registry()
        self._load_versions()

    def _load_versions(self):
        if VERSIONS not in self.registry:
            self.registry[VERSIONS] = {}
            self._save_registry()

    def _save_registry(self):
        with open(self.registry_path, "w") as f:
            json.dump(self.registry, f, indent=4)

    def get_new_version_name(self):
        active_version = self.get_active_version()
        if active_version is None:
            return f"version_1.0.{len(self.get_version_list()) + 1}"
        else:
            new_version = f"{'.'.join(active_version.split('.')[:-1])}.{int(active_version.split('.')[-1]) + 1}"
            return new_version

    def add_new_version(self, path, description=""):
        # Add a new version
        if HISTORY not in self.registry:
            self.registry[HISTORY] = []
        if VERSIONS not in self.registry:
            self.registry[VERSIONS] = {}

        new_version = self.get_new_version_name()
        if new_version in self.registry[VERSIONS]:
            raise ValueError(
                f"Version '{new_version}' already exists in the registry.")

        now = datetime.datetime.now()
        self.registry[VERSIONS][new_version] = {
            "path": path,
            "created_at": now.isoformat(),
            "description": description,
        }

        # Set the new version as the active version
        self.registry[ACTIVE_VERSION] = new_version
        self.registry[HISTORY].append(new_version)
        self._save_registry()

    def get_version(self, version):
        if not self.registry:
            self._load_registry()
        return self.registry[VERSIONS].get(version, None)

    def get_active_version(self):
        if not self.registry:
            self._load_registry()
        return self.registry.get(ACTIVE_VERSION, None)

    def get_version_list(self):
        if not self.registry:
            self._load_registry()
        return list(self.registry[VERSIONS].keys())

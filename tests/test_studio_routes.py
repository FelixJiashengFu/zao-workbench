"""Studio access to existing embeddings and external lookup consent, fully offline."""

from __future__ import annotations

import importlib.util
import os
import unittest
from unittest import mock

_PACKAGES = ("fastapi", "httpx", "multipart", "rdkit", "numpy", "torch", "zao", "sklearn")


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in _PACKAGES), "needs the installed workbench")
class StudioRouteTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        import httpx
        import numpy as np
        from app import server

        cls.server, cls.httpx = server, httpx
        cls.library = {
            "valid_idx": [0, 2, 3, 4],
            "unit": np.array([[0, 1], [1, 0], [0.8, 0.6], [-1, 0]], dtype=np.float32),
            "names": ["A", "invalid", "query", "nearest", "other"],
            "smiles": ["C", "oops", "CCC", "CCCC", "CO"],
        }

    async def asyncSetUp(self):
        self.enterContext(mock.patch.dict(os.environ, {"ZAO_ALLOWED_HOSTS": "", "ZAO_ALLOW_REMOTE_HOST_CONTROL": ""}))
        self.client = await self._client("127.0.0.1")

    async def _client(self, peer):
        transport = self.httpx.ASGITransport(app=self.server.app, client=(peer, 42000))
        return await self.enterAsyncContext(self.httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1/api/studio/"
        ))

    async def test_neighbors_respects_library_indices_and_pins_reference(self):
        with (
            mock.patch.object(self.server, "get_library", return_value=self.library) as load,
            mock.patch.object(self.server, "get_windows_transformer") as encode,
        ):
            response = await self.client.get("neighbors", params={"library": "demo", "index": 2, "limit": 2})
            self.assertEqual(response.status_code, 200)
            load.assert_called_once_with("demo")
            encode.assert_not_called()
            result = response.json()
            self.assertEqual(result["valid_count"], 4)
            rows = result["molecules"]
            self.assertEqual([m["index"] for m in rows], [2, 3, 0])
            self.assertEqual([m["name"] for m in rows], ["query", "nearest", "A"])
            self.assertEqual([m["smiles"] for m in rows], ["CCC", "CCCC", "C"])
            for item, score in zip(rows, [1, 0.8, 0], strict=True):
                self.assertAlmostEqual(item["cosine"], score, places=5)

    async def test_neighbors_rejects_invalid_or_unencoded_indices(self):
        with mock.patch.object(self.server, "get_library", return_value=self.library) as load:
            for index, limit in ((-1, 2), (2, 0), (2, 200)):
                r = await self.client.get("neighbors", params={"library": "demo", "index": index, "limit": limit})
                self.assertEqual(r.status_code, 400)
            load.assert_not_called()
            for index in (1, 99):
                r = await self.client.get("neighbors", params={"library": "demo", "index": index})
                self.assertEqual(r.status_code, 400)
            load.side_effect = self.server.sim.LibraryError("missing library")
            r = await self.client.get("neighbors", params={"library": "missing", "index": 0})
            self.assertEqual(r.status_code, 400)

    async def test_external_requests_require_local_peer_origin_and_named_database(self):
        external = await self._client("192.0.2.8")
        body = {"source": "pubchem", "query": "aspirin"}
        ok = {"X-ZAO-Lookup": "pubchem"}
        with mock.patch.object(self.server.catalog, "lookup") as fetch:
            for client, headers in [
                (self.client, {}), (self.client, {"X-ZAO-Lookup": "chembl"}), (external, ok),
                (self.client, {**ok, "Origin": "https://example.org"}),
                (self.client, [("X-ZAO-Lookup", "pubchem"), ("X-ZAO-Lookup", "pubchem")]),
            ]:
                response = await client.post("lookup", json=body, headers=headers)
                self.assertEqual(response.status_code, 403)
            for invalid in ({"source": "other"}, {"query": ""}, {"query": "X" * 101}):
                response = await self.client.post("lookup", json={**body, **invalid}, headers=ok)
                self.assertEqual(response.status_code, 422)
            fetch.assert_not_called()

    async def test_lookup_forwards_only_selected_query_and_propagates_rate_limits(self):
        rows = [{"name": "Ethanol", "smiles": "CCO", "id": "CHEMBL545", "source": "chembl"}]
        body = {"source": "chembl", "query": "Ethanol"}
        headers = {"X-ZAO-Lookup": "chembl"}
        with mock.patch.object(self.server.catalog, "lookup", return_value=rows) as fetch:
            response = await self.client.post("lookup", json=body, headers=headers)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"molecules": rows})
            fetch.assert_called_once_with("chembl", "Ethanol")
            fetch.side_effect = self.server.catalog.LookupError(429, "busy")
            limited = await self.client.post("lookup", json=body, headers=headers)
            self.assertEqual(limited.status_code, 429)
            self.assertEqual(limited.json(), {"detail": "busy"})

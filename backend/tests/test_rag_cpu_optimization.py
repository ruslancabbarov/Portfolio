import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

import main
import rag
import supabase_db


class RepositoryResolutionTests(unittest.TestCase):
    def test_feedbackiq_is_resolved_without_inventory_scan(self):
        with (
            patch.object(
                rag,
                "find_repository_by_name",
                return_value="RuslanCabbarov/FeedbackIQ",
            ) as find_repository,
            patch.object(
                rag,
                "get_project_inventory",
                side_effect=AssertionError("inventory scan was called"),
            ),
            patch.object(
                rag,
                "list_documents",
                side_effect=AssertionError("document listing was called"),
            ),
        ):
            repository = rag.resolve_target_repository(
                "Explain the FeedbackIQ project"
            )

        self.assertEqual(
            repository,
            (
                "RuslanCabbarov/FeedbackIQ",
                "resolved",
                None,
                f"{rag.GITHUB_USER}/FeedbackIQ",
            ),
        )
        find_repository.assert_called_once_with(
            f"{rag.GITHUB_USER}/FeedbackIQ"
        )

    def test_feedbackiq_follow_up_uses_previous_user_turn(self):
        history = [
            {"role": "user", "content": "Tell me about FeedbackIQ"},
            {"role": "assistant", "content": "It is a project."},
        ]
        with (
            patch.object(
                rag,
                "find_repository_by_name",
                return_value="RuslanCabbarov/FeedbackIQ",
            ) as find_repository,
            patch.object(
                rag,
                "get_project_inventory",
                side_effect=AssertionError("inventory scan was called"),
            ),
            patch.object(
                rag,
                "list_documents",
                side_effect=AssertionError("document listing was called"),
            ),
        ):
            repository = rag.resolve_target_repository(
                "What about its architecture?",
                history,
            )

        self.assertEqual(
            repository,
            (
                "RuslanCabbarov/FeedbackIQ",
                "resolved",
                None,
                f"{rag.GITHUB_USER}/FeedbackIQ",
            ),
        )
        find_repository.assert_called_once_with(
            f"{rag.GITHUB_USER}/FeedbackIQ"
        )

    def test_existing_aliases_still_resolve(self):
        cases = [
            ("Tell me about home credit risk", "Home-Credit-Risk-Management"),
            ("Explain Azerbaijan banking policy", "Azerbaijan-Banking-Intelligence"),
            ("What is the predictive HR model?", "Predictive-HR-Modeling"),
            ("Tell me about end to end data science", "End-to-End-DataScience-Project"),
            ("Tell me about auto mpg", "auto-mpg-app"),
        ]
        for query, project_slug in cases:
            with self.subTest(project_slug=project_slug):
                expected = f"{rag.GITHUB_USER}/{project_slug}"
                with patch.object(
                    rag,
                    "find_repository_by_name",
                    return_value=expected,
                ) as find_repository:
                    self.assertEqual(
                        rag.resolve_target_repository(query),
                        (expected, "resolved", None, expected),
                    )
                find_repository.assert_called_once_with(expected)

    def test_explicit_non_aliased_repository_name_is_targeted(self):
        repository = f"{rag.GITHUB_USER}/portfolio-tools"
        queries = (
            "Summarize the `portfolio-tools` repository",
            "Tell me about portfolio tools project",
            "repository named portfolio-tools",
        )
        for query in queries:
            with self.subTest(query=query):
                with patch.object(
                    rag,
                    "find_repository_by_name",
                    return_value=repository,
                ) as find_repository:
                    resolution = rag.resolve_target_repository(query)

                self.assertEqual(
                    resolution,
                    (repository, "resolved", None, repository),
                )
                find_repository.assert_called_once_with(repository)

    def test_explicit_full_repository_path_preserves_owner(self):
        repository = "another-owner/portfolio-tools"
        with patch.object(
            rag,
            "find_repository_by_name",
            return_value=repository,
        ) as find_repository:
            resolution = rag.resolve_target_repository(
                "Tell me about repository another-owner/portfolio-tools"
            )

        self.assertEqual(
            resolution,
            (repository, "resolved", None, repository),
        )
        find_repository.assert_called_once_with(repository)

    def test_ordinary_question_does_not_scan_or_lookup_repository(self):
        queries = (
            "What is Ruslan's education?",
            "Explain a high-level architecture.",
        )
        for query in queries:
            with self.subTest(query=query):
                with (
                    patch.object(
                        rag,
                        "get_project_inventory",
                        side_effect=AssertionError("inventory scan was called"),
                    ),
                    patch.object(
                        rag,
                        "list_documents",
                        side_effect=AssertionError("document listing was called"),
                    ),
                    patch.object(
                        rag,
                        "find_repository_by_name",
                        side_effect=AssertionError("repository lookup was called"),
                    ),
                ):
                    repository = rag.resolve_target_repository(query)

                self.assertEqual(
                    repository,
                    (None, "not_requested", None, None),
                )

    def test_explicit_repository_lookup_error_returns_status(self):
        with (
            patch.object(
                rag,
                "find_repository_by_name",
                side_effect=RuntimeError("should not be logged"),
            ),
        ):
            resolution = rag.resolve_target_repository(
                "Tell me about FeedbackIQ"
            )

        self.assertEqual(
            resolution,
            (
                None,
                "lookup_error",
                "RuntimeError",
                f"{rag.GITHUB_USER}/FeedbackIQ",
            ),
        )

    def test_explicit_repository_no_match_returns_status(self):
        repository = f"{rag.GITHUB_USER}/missing-project"
        with patch.object(rag, "find_repository_by_name", return_value=None):
            resolution = rag.resolve_target_repository(
                "Tell me about the `missing-project` repository"
            )

        self.assertEqual(
            resolution,
            (None, "not_found", None, repository),
        )

    def test_no_match_is_visible_and_uses_unfiltered_retrieval(self):
        output = io.StringIO()
        with (
            patch.object(rag, "resolve_target_repository",
                         return_value=(
                             None,
                             "not_found",
                             None,
                             f"{rag.GITHUB_USER}/missing-project",
                         )),
            patch.object(rag, "retrieve_scored", return_value=[]),
            patch.object(rag, "LAST_ERROR", None),
            contextlib.redirect_stdout(output),
        ):
            events = list(rag.chat_events(
                "Tell me about the `missing-project` repository"
            ))

        self.assertEqual(events[-1], {"done": True, "sources": []})
        log = json.loads(output.getvalue())
        self.assertIsNone(log["repository"])
        self.assertEqual(
            log["repository_candidate"],
            f"{rag.GITHUB_USER}/missing-project",
        )
        self.assertEqual(log["repository_resolution_status"], "not_found")

    def test_lookup_error_is_visible_and_uses_unfiltered_retrieval(self):
        output = io.StringIO()
        with (
            patch.object(rag, "resolve_target_repository",
                         return_value=(
                             None,
                             "lookup_error",
                             "RuntimeError",
                             f"{rag.GITHUB_USER}/portfolio-tools",
                         )),
            patch.object(rag, "retrieve_scored", return_value=[]),
            patch.object(rag, "LAST_ERROR", None),
            contextlib.redirect_stdout(output),
        ):
            list(rag.chat_events(
                "Tell me about the `portfolio-tools` repository"
            ))

        log = json.loads(output.getvalue())
        self.assertIsNone(log["repository"])
        self.assertEqual(
            log["repository_candidate"],
            f"{rag.GITHUB_USER}/portfolio-tools",
        )
        self.assertEqual(log["repository_resolution_status"], "lookup_error")
        self.assertEqual(log["repository_lookup_error_type"], "RuntimeError")


class SupabaseRepositoryLookupTests(unittest.TestCase):
    class FakeTable:
        def __init__(self, rows):
            self.rows = rows
            self.calls = []
            self.filters = []
            self.limit_value = None

        def select(self, columns):
            self.selected = columns
            return self

        def eq(self, column, value):
            self.filters.append(("eq", column, value))
            return self

        def like(self, column, pattern):
            self.filters.append(("like", column, pattern))
            return self

        def limit(self, value):
            self.limit_value = value
            return self

        def execute(self):
            self.calls.append((self.selected, list(self.filters), self.limit_value))
            rows = self.rows
            for operation, column, expected in self.filters:
                if operation == "eq":
                    if column == "metadata->>repository":
                        rows = [
                            row for row in rows
                            if (row.get("metadata") or {}).get("repository")
                            == expected
                        ]
                    else:
                        rows = [
                            row for row in rows
                            if row.get(column) == expected
                        ]
                else:
                    prefix = expected[:-1]
                    prefix = (
                        prefix
                        .replace("\\_", "_")
                        .replace("\\%", "%")
                        .replace("\\\\", "\\")
                    )
                    rows = [
                        row for row in rows
                        if str(row.get(column, "")).startswith(prefix)
                    ]
            self.filters = []
            return SimpleNamespace(data=rows[:self.limit_value])

    def test_lookup_uses_exact_metadata_path_and_disambiguates_basename(self):
        requested = "portfolio-owner/portfolio-tools"
        table = self.FakeTable([
            {"metadata": {"repository": "other-owner/portfolio-tools"}},
            {"metadata": {"repository": requested}},
        ])
        client = SimpleNamespace(table=lambda table_name: table)
        with patch.object(supabase_db, "get_supabase_client", return_value=client):
            repository = supabase_db.find_repository_by_name(requested)

        self.assertEqual(repository, requested)
        self.assertEqual(
            table.calls[0],
            (
                "metadata",
                [("eq", "metadata->>repository", requested)],
                1,
            ),
        )
        self.assertEqual(len(table.calls), 1)

    def test_lookup_supports_confirmed_legacy_source_id(self):
        repository = "portfolio-owner/portfolio-tools"
        table = self.FakeTable([
            {"source_id": f"github:{repository}"},
        ])
        client = SimpleNamespace(table=lambda table_name: table)
        with patch.object(supabase_db, "get_supabase_client", return_value=client):
            resolved = supabase_db.find_repository_by_name(repository)

        self.assertEqual(resolved, repository)
        self.assertEqual(
            table.calls[1],
            ("source_id", [("eq", "source_id", f"github:{repository}")], 1),
        )

    def test_lookup_supports_confirmed_file_level_source_id_prefix(self):
        repository = "portfolio-owner/portfolio_tools"
        table = self.FakeTable([
            {"source_id": f"github:{repository}:src/app.py"},
        ])
        client = SimpleNamespace(table=lambda table_name: table)
        with patch.object(supabase_db, "get_supabase_client", return_value=client):
            resolved = supabase_db.find_repository_by_name(repository)

        self.assertEqual(resolved, repository)
        self.assertEqual(
            table.calls[2],
            (
                "source_id",
                [("like", "source_id", "github:portfolio-owner/portfolio\\_tools:%")],
                1,
            ),
        )


class ChatBehaviorTests(unittest.TestCase):
    def test_chat_retrieval_logs_are_compact_and_never_include_document_text(self):
        document_text = "PRIVATE_RETRIEVED_TEXT_SENTINEL"
        document = {
            "title": "FeedbackIQ source",
            "text": document_text,
            "url": "https://example.test/repo",
        }
        output = io.StringIO()
        with patch.object(rag, "retrieve_scored",
                          return_value=[(document, 0.9)]) as retrieve:
            with (
                patch.object(rag, "get_project_inventory",
                             side_effect=AssertionError("inventory scan was called")),
                patch.object(rag, "list_documents",
                             side_effect=AssertionError("document listing was called")),
                patch.object(rag, "resolve_target_repository",
                             return_value=(
                                 "RuslanCabbarov/FeedbackIQ",
                                 "resolved",
                                 None,
                                 f"{rag.GITHUB_USER}/FeedbackIQ",
                             )),
                patch.object(rag, "client", object()),
                patch.object(rag, "stream_llm", return_value=iter(["Answer"])),
                patch.object(rag, "LAST_ERROR", None),
                contextlib.redirect_stdout(output),
            ):
                events = list(rag.chat_events("Tell me about FeedbackIQ"))

        self.assertEqual(events[-1], {
            "done": True,
            "sources": [{
                "title": "FeedbackIQ source",
                "url": "https://example.test/repo",
            }],
        })
        self.assertNotIn(document_text, output.getvalue())
        log = json.loads(output.getvalue())
        self.assertEqual(log["repository"], "RuslanCabbarov/FeedbackIQ")
        self.assertEqual(log["document_count"], 1)
        self.assertEqual(log["relevant_document_count"], 1)
        self.assertEqual(log["repository_resolution_status"], "resolved")
        self.assertEqual(
            log["repository_candidate"],
            f"{rag.GITHUB_USER}/FeedbackIQ",
        )
        self.assertGreaterEqual(log["duration_ms"], 0)
        self.assertEqual(log["status"], "ok")
        retrieve.assert_called_once()
        self.assertEqual(
            retrieve.call_args.kwargs["repository"],
            "RuslanCabbarov/FeedbackIQ",
        )
        self.assertEqual(retrieve.call_args.kwargs["top_k"], 15)

    def test_complete_inventory_request_still_enumerates_projects(self):
        projects = [{
            "repository": "RuslanCabbarov/FeedbackIQ",
            "title": "FeedbackIQ",
            "url": "https://example.test/repo",
            "files": ["README.md", "src/app.py"],
        }]
        for query in (
            "List all projects",
            "Show the complete project and file inventory",
        ):
            with self.subTest(query=query):
                with (
                    patch.object(rag, "get_project_inventory",
                                 return_value=projects) as inventory,
                    patch.object(rag, "resolve_target_repository",
                                 side_effect=AssertionError("chat resolver was called")),
                    patch.object(rag, "client", None),
                ):
                    events = list(rag.chat_events(query))

                inventory.assert_called_once_with()
                self.assertIn("README.md", "".join(
                    ev.get("t", "") for ev in events
                ))
                self.assertEqual(events[-1]["done"], True)

    def test_chat_endpoints_preserve_json_and_stream_contracts(self):
        class FakeRag:
            @staticmethod
            def chat_events(message, history):
                yield {"t": "A real "}
                yield {"t": "answer."}
                yield {
                    "done": True,
                    "sources": [{"title": "source", "url": "https://example.test"}],
                }

        from fastapi.testclient import TestClient

        with patch.object(main, "get_rag_service", return_value=FakeRag()):
            client = TestClient(main.app)
            response = client.post(
                "/api/chat",
                json={"message": "Question", "history": []},
            )
            stream_response = client.post(
                "/api/chat/stream",
                json={"message": "Question", "history": []},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "A real answer.")
        self.assertEqual(len(response.json()["sources"]), 1)
        self.assertEqual(stream_response.status_code, 200)
        stream_events = [
            json.loads(line)
            for line in stream_response.text.splitlines()
        ]
        self.assertEqual("".join(
            event.get("t", "") for event in stream_events
        ), "A real answer.")
        self.assertTrue(stream_events[-1]["done"])
        self.assertEqual(len(stream_events[-1]["sources"]), 1)


if __name__ == "__main__":
    unittest.main()

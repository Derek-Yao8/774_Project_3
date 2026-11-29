"""Adapter tests use mocked subprocesses; no network, credentials, or model calls."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from multimodal_agent.planner_backend import CodexPlanner,PlannerError,codex_environment


class PlannerBackendTests(unittest.TestCase):
    def test_api_credentials_removed_without_mutating_environment(self):
        with patch.dict(os.environ,{'OPENAI_API_KEY':'test-only','CODEX_API_KEY':'test-only','KEEP_TEST_VALUE':'yes'}):
            filtered=codex_environment()
            self.assertNotIn('OPENAI_API_KEY',filtered)
            self.assertNotIn('CODEX_API_KEY',filtered)
            self.assertEqual(filtered['KEEP_TEST_VALUE'],'yes')
            self.assertIn('OPENAI_API_KEY',os.environ)

    def test_auth_and_read_only_schema_bound_command(self):
        commands=[]
        def fake_run(command,**kwargs):
            commands.append(command)
            if 'status' in command:return subprocess.CompletedProcess(command,0,'Logged in using ChatGPT','')
            output=Path(command[command.index('--output-last-message')+1])
            output.write_text(json.dumps({'status':'not_recommended','explanation':'Test only','plan_json':'','questions':[]}))
            return subprocess.CompletedProcess(command,0,'{}\n','')
        with tempfile.TemporaryDirectory() as td,patch('multimodal_agent.planner_backend.subprocess.run',side_effect=fake_run):
            response=CodexPlanner(executable='codex-test').propose('Profile only',td)
            self.assertEqual(response['status'],'not_recommended')
        cmd=commands[-1]
        self.assertIn('--output-schema',cmd)
        self.assertEqual(cmd[cmd.index('--sandbox')+1],'read-only')
        self.assertIn('shell_tool',cmd)
        self.assertIn('multi_agent',cmd)

    def test_api_key_login_rejected(self):
        result=subprocess.CompletedProcess([],0,'Logged in using an API key','')
        with patch('multimodal_agent.planner_backend.subprocess.run',return_value=result):
            with self.assertRaises(PlannerError):CodexPlanner(executable='codex-test').check_auth()

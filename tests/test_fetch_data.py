"""A verified install preserves exact bytes and refuses corrupt or occupied destinations."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from scripts.fetch_data import fetch
from settings import WORKDIR


class DownloadTest(unittest.TestCase):
    def setUp(self):
        WORKDIR.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=WORKDIR)
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.source = self.root / 'source' / 'samples_tune'
        self.source.mkdir(parents=True)
        (self.source / 'tokens.bin').write_bytes(bytes(range(32)))
        target = {'model.safetensors': 'known-teacher', 'config.json': 'known-config'}
        (self.source / 'metadata.json').write_text(json.dumps(dict(target_sha256=target, generated_tokens=15)))
        self.manifest = dict(repo_id='example/data', revision='pinned-commit', target_sha256=target, files={})
        for name in ('tokens.bin', 'metadata.json'):
            content = (self.source / name).read_bytes()
            self.manifest['files']['samples_tune/'+name] = dict(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
        self.calls = []

    def download(self, **kwargs):
        self.calls.append(kwargs)
        destination = Path(kwargs['local_dir']) / kwargs['filename']
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.source / Path(kwargs['filename']).name, destination)
        return str(destination)

    def test_public_pinned_download_and_repeat_verification(self):
        destination = fetch(self.manifest, self.root / 'work', ['tune'], downloader=self.download)
        self.assertEqual((destination / 'samples_tune/tokens.bin').read_bytes(), bytes(range(32)))
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(all(call['revision'] == 'pinned-commit' and call['token'] is False for call in self.calls))
        fetch(self.manifest, self.root / 'work', ['tune'], downloader=lambda **_: self.fail('Already installed'))
        fetch(self.manifest, self.root / 'work', ['tune'], verify_only=True)

    def test_corrupt_download_never_becomes_installed_data(self):
        def corrupt(**kwargs):
            output = Path(self.download(**kwargs))
            if output.name == 'tokens.bin':
                output.write_bytes(b'x' * 32)
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            fetch(self.manifest, self.root / 'work', ['tune'], downloader=corrupt)
        self.assertFalse((self.root / 'work/data/true_target/samples_tune').exists())

    def test_dclm_and_samples_coexist_without_repacking(self):
        work = self.root / 'work'
        fetch(self.manifest, work, ['tune'], downloader=self.download)
        prefix = 'dclm_validation'
        original = self.manifest['files']['samples_tune/tokens.bin']
        metadata = dict(predicted_tokens=15, num_sequences=1, context_length=16, sha256=original['sha256'])
        content = json.dumps(metadata).encode()
        (self.source / 'metadata.json').write_bytes(content)
        manifest = dict(repo_id='example/data', revision='pinned-dclm', directory_prefix='dclm',
                        download_directory='teacher_dclm_ctx16_v1', files={
                            prefix+'/tokens.bin': original,
                            prefix+'/metadata.json': dict(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())})
        destination = fetch(manifest, work, ['validation'], downloader=self.download)
        self.assertEqual((destination / prefix / 'tokens.bin').read_bytes(), bytes(range(32)))
        self.assertEqual((destination / 'samples_tune/tokens.bin').read_bytes(), bytes(range(32)))
        fetch(manifest, work, ['validation'], verify_only=True)

    def test_existing_data_is_never_replaced(self):
        destination = self.root / 'work/data/true_target/samples_tune'
        destination.mkdir(parents=True)
        original = destination / 'tokens.bin'
        original.write_bytes(b'existing incomplete data')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            fetch(self.manifest, self.root / 'work', ['tune'], downloader=self.download)
        self.assertEqual(original.read_bytes(), b'existing incomplete data')
        self.assertFalse(self.calls)


if __name__ == '__main__':
    unittest.main()

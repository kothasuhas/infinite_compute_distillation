"""Model downloads are pinned, exact, repeatable, and cannot replace existing checkpoints."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from scripts.fetch_models import fetch_model
from settings import WORKDIR


class ModelDownloadTest(unittest.TestCase):
    def setUp(self):
        WORKDIR.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=WORKDIR)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        self.source.mkdir()
        self.calls = []
        files = {}
        for name, data in [('config.json', b'{"model_type":"llama"}'),
                           ('model.safetensors', b'checkpoint fixture bytes'),
                           ('tokenizer.json', b'{"test":"tokenizer"}')]:
            (self.source / name).write_bytes(data)
            files[name] = dict(path='students/example/'+name, bytes=len(data),
                               sha256=hashlib.sha256(data).hexdigest())
        self.manifest = dict(repo_id='example/models', revision='fixed-model-revision', models={
            'example': dict(kind='student', directory='published_students/example',
                            subfolder='students/example', files=files)})

    def download(self, **kwargs):
        self.calls.append(kwargs)
        destination = Path(kwargs['local_dir']) / kwargs['filename']
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.source / Path(kwargs['filename']).name, destination)
        return str(destination)

    def test_pinned_public_model_and_tokenizer_install_then_verify(self):
        model = fetch_model(self.manifest, 'example', self.root / 'work', downloader=self.download)
        self.assertEqual((model / 'model.safetensors').read_bytes(), b'checkpoint fixture bytes')
        self.assertTrue((model / 'tokenizer.json').is_file())
        self.assertTrue(all(c['token'] is False and c['revision']=='fixed-model-revision' for c in self.calls))
        fetch_model(self.manifest, 'example', self.root / 'work', downloader=lambda **_: self.fail('Already installed'))

    def test_corrupt_model_is_never_installed(self):
        def corrupt(**kwargs):
            result = self.download(**kwargs)
            if result.endswith('model.safetensors'):
                Path(result).write_bytes(b'wrong weights')
        with self.assertRaisesRegex(ValueError, 'corrupt artifact'):
            fetch_model(self.manifest, 'example', self.root / 'work', downloader=corrupt)
        self.assertFalse((self.root / 'work/ckpts/published_students/example').exists())

    def test_existing_checkpoint_is_not_replaced(self):
        existing = self.root / 'existing'
        existing.mkdir()
        (existing / 'model.safetensors').write_bytes(b'own model')
        with self.assertRaisesRegex(ValueError, 'corrupt artifact'):
            fetch_model(self.manifest, 'example', self.root / 'work', downloader=self.download, destination=existing)
        self.assertEqual((existing / 'model.safetensors').read_bytes(), b'own model')
        self.assertFalse(self.calls)


if __name__ == '__main__':
    unittest.main()

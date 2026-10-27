"""The packaged HF tokenizer must preserve original SentencePiece token IDs."""
import importlib.util
import unittest
from experiments.true_target.spec import FROZEN


@unittest.skipUnless((FROZEN / 'tokenizer.model').exists()
                     and importlib.util.find_spec('transformers') is not None
                     and importlib.util.find_spec('sentencepiece') is not None,
                     'Install the public teacher and training dependencies for tokenizer parity')
class PublicTokenizerTest(unittest.TestCase):
    def test_saved_fast_tokenizer_matches_original_normalization(self):
        import sentencepiece as spm
        from transformers import AutoTokenizer
        original = spm.SentencePieceProcessor(model_file=str(FROZEN / 'tokenizer.model'))
        public = AutoTokenizer.from_pretrained(FROZEN, local_files_only=True)
        texts = ['', 'Hello world!', ' leading spaces', '  two  spaces  ', '\nline\n',
                 'Unicode: café π 日本語 🙂', '\t tab\r\n', 'a'*100,
                 '<s> literal </s>', '<unk>', 'fullwidth: ＡＢＣ １２３']
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(public.encode(text, add_special_tokens=False, verbose=False),
                                 original.encode(text, out_type=int))
        self.assertEqual((len(public), public.bos_token_id, public.eos_token_id), (4096, 1, 2))


if __name__ == '__main__':
    unittest.main()

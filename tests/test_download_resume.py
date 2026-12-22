import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('fetcher',Path(__file__).parents[1]/'scripts/fetch_domino_fdm.py')
fetcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(fetcher)


class Response:
    status_code=206
    headers={'Content-Range':'bytes 103-105/1000'}
    url='https://cdn.example/model'
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def raise_for_status(self):pass
    def iter_content(self,size):yield b'def'


class DownloadResumeTests(unittest.TestCase):
    def test_stream_interruption_resumes_written_bytes(self):
        class Broken(Response):
            def iter_content(self,size):
                yield b'd'
                raise fetcher.requests.exceptions.ChunkedEncodingError('interrupted')
        class Resumed(Response):
            headers={'Content-Range':'bytes 104-105/1000'}
            def iter_content(self,size):yield b'ef'
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'chunk';path.write_bytes(b'abc')
            with patch.object(fetcher,'get_with_retry',side_effect=[Broken(),Resumed()]) as get:
                fetcher.fetch_range(('model',100,105,path),'https://hf-mirror.com','owner/model','revision')
            self.assertEqual(path.read_bytes(),b'abcdef')
            self.assertEqual([c.kwargs['headers']['Range'] for c in get.call_args_list],['bytes=103-105','bytes=104-105'])

    def test_stream_retry_budget_preserves_data(self):
        class Broken(Response):
            def iter_content(self,size):
                raise fetcher.requests.exceptions.ChunkedEncodingError('interrupted')
                yield b''
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'chunk';path.write_bytes(b'abc')
            with patch.object(fetcher,'get_with_retry',return_value=Broken()) as get:
                with self.assertRaises(fetcher.requests.exceptions.ChunkedEncodingError):
                    fetcher.fetch_range(('model',100,105,path),'https://hf-mirror.com','owner/model','revision',attempts=2)
                self.assertEqual(get.call_count,2)
            self.assertEqual(path.read_bytes(),b'abc')

    def test_partial_chunk_appends_only_missing_bytes(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'chunk';path.write_bytes(b'abc')
            with patch.object(fetcher,'get_with_retry',return_value=Response()) as get:
                fetcher.fetch_range(('model',100,105,path),'https://hf-mirror.com','owner/model','revision')
            self.assertEqual(path.read_bytes(),b'abcdef')
            self.assertTrue(get.call_args.args[0].startswith('https://hf-mirror.com/'))
            self.assertEqual(get.call_args.kwargs['headers']['Range'],'bytes=103-105')

    def test_complete_chunk_is_not_requested(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'chunk';path.write_bytes(b'abcdef')
            with patch.object(fetcher,'get_with_retry') as get:
                fetcher.fetch_range(('model',100,105,path),'https://hf-mirror.com','owner/model','revision')
                get.assert_not_called()

    def test_bad_range_preserves_partial_chunk(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'chunk';path.write_bytes(b'abc');response=Response();response.status_code=200
            with patch.object(fetcher,'get_with_retry',return_value=response),self.assertRaises(ValueError):
                fetcher.fetch_range(('model',100,105,path),'https://hf-mirror.com','owner/model','revision')
            self.assertEqual(path.read_bytes(),b'abc')

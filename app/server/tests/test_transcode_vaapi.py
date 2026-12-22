"""Tests for transcoding on an Intel GPU through VA-API (TRANSCODE_GPU_VENDOR=intel).

Run from app/server, with the server's requirements installed:

    python -m unittest discover -s tests
"""
import os
import unittest
from unittest import mock

from fireshare import util


def names(encoders):
    return [e['name'] for e in encoders]


class EncoderChoiceTest(unittest.TestCase):
    def candidates(self, vendor, use_gpu=True, preference='auto'):
        with mock.patch.dict(os.environ, {'TRANSCODE_GPU_VENDOR': vendor}):
            return names(util._get_encoder_candidates(use_gpu, preference))

    def test_nvidia_is_the_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(util.gpu_vendor(), 'nvidia')
            self.assertEqual(names(util._get_encoder_candidates(True))[0], 'H.264 NVENC')

    def test_intel_uses_vaapi_then_the_cpu(self):
        self.assertEqual(self.candidates('intel'), ['H.264 VA-API', 'H.264 CPU', 'AV1 CPU'])
        self.assertEqual(self.candidates('intel', preference='h264'), ['H.264 VA-API', 'H.264 CPU'])
        self.assertEqual(self.candidates('intel', preference='av1'), ['AV1 CPU'])

    def test_intel_without_the_gpu_is_the_cpu(self):
        self.assertEqual(self.candidates('intel', use_gpu=False), ['H.264 CPU', 'AV1 CPU'])

    def test_vendor_is_case_insensitive(self):
        self.assertEqual(self.candidates(' Intel '), ['H.264 VA-API', 'H.264 CPU', 'AV1 CPU'])


class EditorRenderTest(unittest.TestCase):
    def test_intel_renders_on_the_cpu(self):
        from fireshare.api import editor
        with mock.patch.dict(os.environ, {'TRANSCODE_GPU_VENDOR': 'intel'}):
            self.assertFalse(editor._use_gpu('gpu'))
            self.assertFalse(editor._use_gpu('auto'))

    def test_nvidia_can_still_render_on_the_gpu(self):
        from fireshare.api import editor
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(editor._use_gpu('gpu'))


class VaapiCommandTest(unittest.TestCase):
    def setUp(self):
        with mock.patch.dict(os.environ, {'TRANSCODE_GPU_VENDOR': 'intel'}):
            self.vaapi = util._get_encoder_candidates(True)[0]

    def test_scales_on_the_gpu(self):
        args = util._transcode_output_args(720, self.vaapi, 60.0)
        self.assertEqual(args[args.index('-vf') + 1], 'format=nv12|vaapi,hwupload,scale_vaapi=w=-2:h=720:format=nv12:extra_hw_frames=16')
        self.assertNotIn('-pix_fmt', args)

    def test_a_ceiling_uses_qvbr_with_it_as_the_target(self):
        args = util._transcode_output_args(720, self.vaapi, 60.0)
        self.assertEqual(args[args.index('-rc_mode') + 1], 'QVBR')
        self.assertEqual(args[args.index('-global_quality') + 1], '33')
        self.assertEqual(args[args.index('-b:v') + 1], '7500k')
        self.assertEqual(args[args.index('-maxrate') + 1], '7500k')
        self.assertNotIn('-qp', args)

    def test_no_ceiling_keeps_a_fixed_quantiser(self):
        args = util._transcode_output_args(None, self.vaapi, 60.0, video_filter='zscale=t=linear')
        self.assertEqual(args[args.index('-qp') + 1], '23')
        self.assertNotIn('-rc_mode', args)
        self.assertNotIn('-maxrate', args)

    def test_a_given_filter_is_uploaded_after(self):
        args = util._transcode_output_args(None, self.vaapi, 60.0, video_filter='zscale=t=linear')
        self.assertEqual(args[args.index('-vf') + 1], 'zscale=t=linear,format=nv12|vaapi,hwupload')

    def test_device_comes_before_the_input(self):
        cmd = util._build_transcode_command('in.mp4', 'out.mp4', 720, self.vaapi)
        self.assertLess(cmd.index('-init_hw_device'), cmd.index('-i'))
        self.assertEqual(cmd[cmd.index('-init_hw_device') + 1], f'vaapi=va:{util.VAAPI_DEVICE}')

    def test_the_gpu_decodes_before_the_input(self):
        cmd = util._build_transcode_command('in.mp4', 'out.mp4', 720, self.vaapi)
        self.assertLess(cmd.index('-hwaccel'), cmd.index('-i'))
        self.assertEqual(cmd[cmd.index('-hwaccel_output_format') + 1], 'vaapi')

    def test_a_cpu_filter_or_forced_decoder_decodes_on_the_cpu(self):
        filtered = util._build_transcode_command('in.mp4', 'out.mp4', None, self.vaapi, video_filter='crop=100:100')
        dav1d = util._build_transcode_command('in.mp4', 'out.mp4', 720, self.vaapi, input_decoder='libdav1d')
        for cmd in (filtered, dav1d):
            self.assertNotIn('-hwaccel', cmd)
            self.assertIn('-init_hw_device', cmd)

    def test_other_encoders_are_unchanged(self):
        cpu = util._get_encoder_candidates(False)[0]
        cmd = util._build_transcode_command('in.mp4', 'out.mp4', 720, cpu)
        self.assertNotIn('-init_hw_device', cmd)
        self.assertNotIn('-hwaccel', cmd)
        self.assertEqual(cmd[cmd.index('-vf') + 1], 'scale=-2:720')


if __name__ == '__main__':
    unittest.main()

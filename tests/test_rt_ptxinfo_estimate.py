"""Resource-estimate contract tests, including real PTXAS compilation."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from rt_ptxinfo_estimate import estimate, register_report, translate

HEAD = '.version 6.2\n.target sm_30\n'
ROOT = HEAD + '''
.extern .func (.param .b32 result) callee(.param .b32 arg);
.entry root() {
 .reg .b32 %a;
 .reg .b64 %ptr;
 .param .b32 arg;
 .param .b32 result;
 load_vulkan_descriptor %ptr, 0, 0;
 ld.volatile.global.b32 %a, [%ptr];
 st.param.b32 [arg], %a;
 call (result), callee, (arg);
 ld.param.b32 %a, [result];
 st.volatile.global.b32 [%ptr], %a;
 ret;
}
'''
CALLEE = HEAD + '''
.visible .func (.param .b32 result) callee(.param .b32 arg) {
 .reg .b32 %x;
 ld.param.b32 %x, [arg];
 add.u32 %x, %x, 7;
 st.param.b32 [result], %x;
 ret;
}
'''


class TranslateTests(unittest.TestCase):
    def test_publication_annotation_has_no_hardware_uses(self):
        text, ops = translate('// rtcore_sm_publication_model=store_v1\n'
                              'rt_publish_trace_context %validation_only;')
        self.assertNotIn('volatile', text)
        self.assertTrue(ops[0]['excluded_from_hardware_budget'])
        # Without the candidate marker this remains the real old operation.
        with self.assertRaises(ValueError):
            translate('rt_publish_trace_context %validation_only;')

    def test_alias_input_precedes_output(self):
        source = '.reg .u64 %p;\nrt_traverse %p, %p, %p;'
        text, ops = translate(source)
        self.assertLess(text.index('st.volatile'), text.index('ld.volatile'))
        self.assertEqual(len(ops), 1)
        self.assertNotIn('mov.u64 %p, 0', text)

    def test_predicated_output(self):
        text, _ = translate('.reg .pred %p;\n.reg .pred %r;\n@%p rt_report_active.pred %r;')
        self.assertIn('@%p ld.volatile', text)
        self.assertIn('@%p setp.', text)
        self.assertNotIn('@%p .reg', text)

    def test_texture_outputs_not_inputs(self):
        text, _ = translate('.reg .b64 %a;\n.reg .f32 %v<6>;\ntxl %a, %a, %v0, %v1, %v2, %v3, %v4, %v5, 0;')
        self.assertEqual(text.count('ld.volatile'), 4)
        self.assertEqual(text.count('st.volatile'), 4)

    def test_no_operand_control(self):
        text, _ = translate('end_trace_ray ;')
        self.assertIn('st.volatile', text)

    def test_retained_terminate_entry_has_no_register_operands(self):
        text, ops = translate('rt_terminate_ray;')
        self.assertIn('st.volatile.global.b32', text)
        self.assertEqual(ops[0]['opcode'], 'rt_terminate_ray')
        self.assertEqual(ops[0]['operands'], [])

    def test_unmapped_type_rejected(self):
        with self.assertRaises(ValueError):
            translate('rt_traverse %missing, 0, 0;')

    def test_unknown_not_guessed(self):
        text, ops = translate('unknown_custom %a, %b;')
        self.assertIn('unknown_custom', text)
        self.assertEqual(ops, [])

    def test_report_parsing(self):
        log = "ptxas info : Compiling entry function 'root' for 'sm_75'\nUsed 36 registers\n"
        self.assertEqual(register_report(log), {'root': 36})


@unittest.skipUnless(shutil.which('ptxas'), 'requires CUDA PTXAS')
class AssemblyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/'root.ptx').write_text(ROOT)
        (self.root/'callee.ptx').write_text(CALLEE)

    def test_whole_pipeline_target_and_cache(self):
        first = estimate(self.root, 75)
        self.assertIn('callee', first['defined_functions'])
        self.assertIn("for 'sm_75'", first['ptxas_log'])
        self.assertGreater(first['registers']['root'], 0)
        self.assertEqual(first, estimate(self.root, 75))
        (self.root/'callee.ptx').write_text(CALLEE.replace('7;', '9;'))
        self.assertNotEqual(first['cache_key'], estimate(self.root, 75)['cache_key'])
        self.assertNotEqual(first['cache_key'], estimate(self.root, 80)['cache_key'])

    def test_audit_output_is_not_executable_input(self):
        first = estimate(self.root, 75)
        (self.root/'root.ptx.dependency-audit.ptx').write_text('not a shader')
        (self.root/'pipeline-audit.ptx').write_text('not a shader')
        self.assertEqual(first, estimate(self.root, 75))

    def test_missing_callee_rejected(self):
        (self.root/'callee.ptx').unlink()
        with self.assertRaisesRegex(ValueError, 'unresolved'):
            estimate(self.root, 75)

    def test_retained_terminate_entry_compiles(self):
        (self.root/'root.ptx').write_text(ROOT.replace('ret;', 'rt_terminate_ray;\nret;'))
        report = estimate(self.root, 75)
        self.assertGreater(report['registers']['root'], 0)

    def test_unknown_opcode_rejected(self):
        (self.root/'root.ptx').write_text(ROOT.replace('ret;', 'not_a_real_opcode;\nret;'))
        with self.assertRaises(RuntimeError):
            estimate(self.root, 75)
        self.assertFalse((self.root/'.rt-ptxas-resource-estimate.json').exists())

    def test_implicit_texture_dependency_rejected(self):
        with patch.dict(os.environ, VULKAN_SIM_LAUNCHER_WORKLOAD='raytracing_extended'):
            with self.assertRaisesRegex(ValueError, 'implicit txl'):
                estimate(self.root, 75)

    def test_bad_target_rejected(self):
        with self.assertRaises(ValueError):
            estimate(self.root, 0)


if __name__ == '__main__':
    unittest.main()

"""
测试安全参数配置验证。
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.security.params import verify_security_parameters, SECURITY_ANALYSIS


class TestSecurityParameters:
    def test_fm64_report(self):
        report = verify_security_parameters("FM64")
        assert report["protocol"] == "ABY3"
        assert report["field"] == "FM64"
        assert report["lambda_achieved"] == 61
        assert "AES" in report["equivalent_aes"]

    def test_fm128_report(self):
        report = verify_security_parameters("FM128")
        assert report["field"] == "FM128"
        assert report["lambda_achieved"] == 128
        assert report["meets_standard"] == True

    def test_f2k_report(self):
        report = verify_security_parameters("F2K")
        assert report["meets_standard"] == True
        assert report["lambda_achieved"] >= 128

    def test_security_analysis_structure(self):
        """确保安全分析字典结构完整"""
        assert "protocol" in SECURITY_ANALYSIS
        assert "lambda_bits_achieved" in SECURITY_ANALYSIS
        assert "fm64" in SECURITY_ANALYSIS["lambda_bits_achieved"]
        assert "f2k" in SECURITY_ANALYSIS["lambda_bits_achieved"]
        assert SECURITY_ANALYSIS["lambda_bits_achieved"]["f2k"] >= 128

    def test_security_report_text_length(self):
        """确保报告文本不为空且有足够信息"""
        from src.security.params import get_security_report_text
        report = get_security_report_text()
        assert len(report) > 100
        assert "ABY3" in report
        assert "128" in report

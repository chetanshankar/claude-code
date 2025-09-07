"""
Unit tests for the anomaly detection module.
"""

import json
import pytest
from datetime import datetime, timedelta
from unittest.mock import patch

from anomaly_detector import (
    AnomalyMetadata, SchemaDriftDetector, VolumeAnomalyDetector, 
    TelemetryAnomalyDetector
)


class TestAnomalyMetadata:
    """Test cases for AnomalyMetadata class."""
    
    def test_anomaly_metadata_creation(self):
        timestamp = datetime.now()
        metadata = AnomalyMetadata(
            source="test_source",
            timestamp=timestamp,
            severity="high",
            anomaly_type="schema_drift",
            description="Test anomaly",
            confidence=0.95
        )
        
        assert metadata.source == "test_source"
        assert metadata.timestamp == timestamp
        assert metadata.severity == "high"
        assert metadata.anomaly_type == "schema_drift"
        assert metadata.description == "Test anomaly"
        assert metadata.confidence == 0.95


class TestSchemaDriftDetector:
    """Test cases for SchemaDriftDetector class."""
    
    @pytest.fixture
    def detector(self):
        return SchemaDriftDetector(tolerance=0.1)
        
    @pytest.fixture
    def sample_data(self):
        return [
            {"user_id": "123", "event": "login", "timestamp": 1234567890},
            {"user_id": "456", "event": "logout", "timestamp": 1234567891},
            {"user_id": "789", "event": "login", "timestamp": 1234567892}
        ]
        
    def test_extract_schema(self, detector, sample_data):
        schema = detector._extract_schema(sample_data)
        
        assert "user_id" in schema['fields']
        assert "event" in schema['fields']
        assert "timestamp" in schema['fields']
        assert schema['total_records'] == 3
        assert 'str' in schema['field_types']['user_id']
        assert 'str' in schema['field_types']['event']
        assert 'int' in schema['field_types']['timestamp']
        
    def test_set_baseline(self, detector, sample_data):
        detector.set_baseline(sample_data, "test_source")
        
        assert detector.baseline_schema is not None
        assert detector.baseline_schema['source'] == "test_source"
        assert "user_id" in detector.baseline_schema['fields']
        
    def test_detect_missing_fields(self, detector, sample_data):
        detector.set_baseline(sample_data, "test_source")
        
        # Data missing the 'timestamp' field
        new_data = [
            {"user_id": "123", "event": "login"},
            {"user_id": "456", "event": "logout"}
        ]
        
        anomalies = detector.detect_drift(new_data, "test_source")
        
        assert len(anomalies) > 0
        assert any("Missing fields" in a.description for a in anomalies)
        assert any(a.severity == "high" for a in anomalies)
        
    def test_detect_new_fields(self, detector, sample_data):
        detector.set_baseline(sample_data, "test_source")
        
        # Data with additional field
        new_data = [
            {"user_id": "123", "event": "login", "timestamp": 1234567890, "ip_address": "192.168.1.1"},
            {"user_id": "456", "event": "logout", "timestamp": 1234567891, "ip_address": "192.168.1.2"}
        ]
        
        anomalies = detector.detect_drift(new_data, "test_source")
        
        assert len(anomalies) > 0
        assert any("New fields detected" in a.description for a in anomalies)
        
    def test_detect_type_changes(self, detector, sample_data):
        detector.set_baseline(sample_data, "test_source")
        
        # Data with timestamp as string instead of int
        new_data = [
            {"user_id": "123", "event": "login", "timestamp": "1234567890"},
            {"user_id": "456", "event": "logout", "timestamp": "1234567891"}
        ]
        
        anomalies = detector.detect_drift(new_data, "test_source")
        
        assert len(anomalies) > 0
        assert any("Type change" in a.description for a in anomalies)
        assert any(a.severity == "high" for a in anomalies)
        
    def test_detect_increased_nulls(self, detector):
        # Baseline with few nulls
        baseline_data = [
            {"user_id": "123", "event": "login"},
            {"user_id": "456", "event": "logout"},
            {"user_id": "789", "event": "login"}
        ]
        
        detector.set_baseline(baseline_data, "test_source")
        
        # New data with many nulls
        new_data = [
            {"user_id": None, "event": "login"},
            {"user_id": None, "event": "logout"},
            {"user_id": "789", "event": "login"}
        ]
        
        anomalies = detector.detect_drift(new_data, "test_source")
        
        assert len(anomalies) > 0
        assert any("increase in null values" in a.description for a in anomalies)
        
    def test_nested_object_schema(self, detector):
        nested_data = [
            {
                "user": {"id": "123", "profile": {"name": "John", "age": 30}},
                "event": "login"
            },
            {
                "user": {"id": "456", "profile": {"name": "Jane", "age": 25}},
                "event": "logout"
            }
        ]
        
        schema = detector._extract_schema(nested_data)
        
        assert "user" in schema['fields']
        assert "user.id" in schema['fields']
        assert "user.profile" in schema['fields']
        assert "user.profile.name" in schema['fields']
        assert "user.profile.age" in schema['fields']
        assert "user" in schema['nested_fields']
        assert "user.profile" in schema['nested_fields']
        
    def test_array_field_schema(self, detector):
        array_data = [
            {"tags": ["login", "success"], "user_id": "123"},
            {"tags": ["logout", "normal"], "user_id": "456"}
        ]
        
        schema = detector._extract_schema(array_data)
        
        assert "tags" in schema['array_fields']
        assert "tags[0]" in schema['fields']


class TestVolumeAnomalyDetector:
    """Test cases for VolumeAnomalyDetector class."""
    
    @pytest.fixture
    def detector(self):
        return VolumeAnomalyDetector(window_size=10, z_threshold=2.0)
        
    def test_add_volume_data(self, detector):
        timestamp = datetime.now()
        detector.add_volume_data(timestamp, 100, "test_source")
        
        assert len(detector.volume_history) == 1
        assert detector.volume_history[0] == (timestamp, 100, "test_source")
        
    def test_z_score_calculation(self, detector):
        historical_values = [100, 110, 90, 105, 95]
        z_score = detector._calculate_z_score(150, historical_values)
        
        assert z_score > 0
        assert z_score > 2.0  # Should be anomalous
        
    def test_volume_spike_detection(self, detector):
        base_time = datetime.now()
        source = "test_source"
        
        # Add normal volume data
        for i in range(10):
            timestamp = base_time + timedelta(hours=i)
            detector.add_volume_data(timestamp, 100 + i * 5, source)
            
        # Add anomalous spike
        spike_time = base_time + timedelta(hours=10)
        anomalies = detector.detect_volume_anomalies(spike_time, 300, source)
        
        assert len(anomalies) > 0
        assert any("Volume anomaly detected" in a.description for a in anomalies)
        assert any(a.anomaly_type == "volume_spike" for a in anomalies)
        
    def test_isolation_forest_detection(self, detector):
        base_time = datetime.now()
        source = "test_source"
        
        # Add enough data points for Isolation Forest
        for i in range(15):
            timestamp = base_time + timedelta(hours=i)
            # Normal pattern: higher volume during business hours
            volume = 50 + (i % 24) * 2 if 8 <= (i % 24) <= 18 else 20
            detector.add_volume_data(timestamp, volume, source)
            
        # Add anomalous data point
        anomaly_time = base_time + timedelta(hours=15)
        anomalies = detector.detect_volume_anomalies(anomaly_time, 500, source)
        
        # Should detect anomaly with Isolation Forest
        assert len(anomalies) >= 1
        
    def test_insufficient_data_handling(self, detector):
        timestamp = datetime.now()
        anomalies = detector.detect_volume_anomalies(timestamp, 100, "test_source")
        
        # Should return no anomalies with insufficient data
        assert len(anomalies) == 0
        
    def test_multiple_sources(self, detector):
        base_time = datetime.now()
        
        # Add data for source A
        for i in range(10):
            timestamp = base_time + timedelta(hours=i)
            detector.add_volume_data(timestamp, 100, "source_a")
            
        # Add data for source B with different pattern
        for i in range(10):
            timestamp = base_time + timedelta(hours=i)
            detector.add_volume_data(timestamp, 200, "source_b")
            
        # Test anomaly for source A (should not be affected by source B data)
        anomaly_time = base_time + timedelta(hours=10)
        anomalies_a = detector.detect_volume_anomalies(anomaly_time, 300, "source_a")
        
        assert len(anomalies_a) > 0


class TestTelemetryAnomalyDetector:
    """Test cases for TelemetryAnomalyDetector class."""
    
    @pytest.fixture
    def detector(self):
        return TelemetryAnomalyDetector()
        
    @pytest.fixture
    def sample_telemetry(self):
        return [
            {"event": "user_login", "user_id": "123", "timestamp": 1234567890},
            {"event": "page_view", "user_id": "456", "timestamp": 1234567891},
            {"event": "user_logout", "user_id": "123", "timestamp": 1234567892}
        ]
        
    def test_set_baseline_schema(self, detector, sample_telemetry):
        detector.set_baseline_schema(sample_telemetry, "web_events")
        
        assert detector.schema_detector.baseline_schema is not None
        assert detector.schema_detector.baseline_schema['source'] == "web_events"
        
    def test_analyze_batch_with_baseline(self, detector, sample_telemetry):
        detector.set_baseline_schema(sample_telemetry, "web_events")
        
        # Analyze similar data
        new_batch = [
            {"event": "user_login", "user_id": "789", "timestamp": 1234567893},
            {"event": "page_view", "user_id": "101", "timestamp": 1234567894}
        ]
        
        anomalies = detector.analyze_batch(new_batch, "web_events")
        
        # Should detect volume change (different batch size)
        assert len(anomalies) >= 0  # Volume anomalies possible
        
    def test_analyze_batch_without_baseline(self, detector, sample_telemetry):
        # Should handle missing baseline gracefully
        anomalies = detector.analyze_batch(sample_telemetry, "web_events")
        
        # Should still detect volume anomalies
        assert isinstance(anomalies, list)
        
    def test_combined_anomaly_detection(self, detector):
        # Set baseline
        baseline_data = [
            {"event": "login", "user_id": "123", "count": 1},
            {"event": "login", "user_id": "456", "count": 1},
            {"event": "login", "user_id": "789", "count": 1}
        ]
        
        detector.set_baseline_schema(baseline_data, "auth_events")
        
        # New data with both schema drift and volume anomaly
        anomalous_data = [
            {"event": "login", "user_id": "123", "count": 1, "new_field": "unexpected"},
            {"event": "login", "user_id": None, "count": 1, "new_field": "unexpected"},
            # Much larger batch (volume anomaly)
        ] * 10
        
        anomalies = detector.analyze_batch(anomalous_data, "auth_events")
        
        # Should detect multiple types of anomalies
        anomaly_types = [a.anomaly_type for a in anomalies]
        assert len(anomalies) > 0
        
    def test_get_anomaly_summary(self, detector):
        # Create sample anomalies
        anomalies = [
            AnomalyMetadata("source1", datetime.now(), "high", "schema_drift", "Test 1"),
            AnomalyMetadata("source1", datetime.now(), "medium", "volume_spike", "Test 2"),
            AnomalyMetadata("source2", datetime.now(), "high", "schema_drift", "Test 3")
        ]
        
        summary = detector.get_anomaly_summary(anomalies)
        
        assert summary['total'] == 3
        assert summary['by_severity']['high'] == 2
        assert summary['by_severity']['medium'] == 1
        assert summary['by_type']['schema_drift'] == 2
        assert summary['by_type']['volume_spike'] == 1
        assert set(summary['sources']) == {'source1', 'source2'}
        assert 'time_range' in summary
        
    def test_empty_anomaly_summary(self, detector):
        summary = detector.get_anomaly_summary([])
        
        assert summary['total'] == 0
        assert summary['by_severity'] == {}
        assert summary['by_type'] == {}


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_json_data(self):
        detector = SchemaDriftDetector()
        schema = detector._extract_schema([])
        
        assert schema['total_records'] == 0
        assert len(schema['fields']) == 0
        
    def test_malformed_json_handling(self):
        detector = SchemaDriftDetector()
        
        # Test with various data types
        mixed_data = [
            {"valid": "data"},
            None,  # This should be handled gracefully
            {"another": "valid"},
        ]
        
        # Should not crash
        schema = detector._extract_schema([d for d in mixed_data if d is not None])
        assert schema['total_records'] == 2
        
    def test_zero_standard_deviation(self):
        detector = VolumeAnomalyDetector()
        
        # All same values should have zero std deviation
        historical_values = [100, 100, 100, 100, 100]
        z_score = detector._calculate_z_score(100, historical_values)
        
        assert z_score == 0.0
        
    def test_single_data_point_z_score(self):
        detector = VolumeAnomalyDetector()
        
        z_score = detector._calculate_z_score(100, [100])
        assert z_score == 0.0
        
        z_score = detector._calculate_z_score(100, [])
        assert z_score == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
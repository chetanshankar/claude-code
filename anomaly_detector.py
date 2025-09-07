"""
Anomaly Detection Module for JSON Telemetry Data

This module detects schema drift and volume anomalies in JSON telemetry data
using statistical and rule-based methods with explainable models.
"""

import json
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict, Counter

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class AnomalyMetadata:
    """Metadata for anomaly detection results."""
    
    def __init__(self, source: str, timestamp: datetime, severity: str, 
                 anomaly_type: str, description: str, confidence: float = 0.0):
        self.source = source
        self.timestamp = timestamp
        self.severity = severity  # 'low', 'medium', 'high', 'critical'
        self.anomaly_type = anomaly_type  # 'schema_drift', 'volume_spike', etc.
        self.description = description
        self.confidence = confidence


class SchemaDriftDetector:
    """Detects schema drift in JSON telemetry data."""
    
    def __init__(self, tolerance: float = 0.1):
        self.tolerance = tolerance
        self.baseline_schema: Optional[Dict] = None
        self.schema_history: List[Dict] = []
        
    def _extract_schema(self, json_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Extract schema information from JSON data."""
        schema = {
            'fields': set(),
            'field_types': defaultdict(set),
            'nested_fields': set(),
            'array_fields': set(),
            'null_counts': defaultdict(int),
            'total_records': len(json_data)
        }
        
        for record in json_data:
            self._analyze_record(record, schema, prefix='')
            
        # Convert sets to lists for JSON serialization
        schema['fields'] = list(schema['fields'])
        schema['nested_fields'] = list(schema['nested_fields'])
        schema['array_fields'] = list(schema['array_fields'])
        schema['field_types'] = {k: list(v) for k, v in schema['field_types'].items()}
        
        return schema
    
    def _analyze_record(self, record: Any, schema: Dict, prefix: str = ''):
        """Recursively analyze a record to extract schema information."""
        if isinstance(record, dict):
            for key, value in record.items():
                full_key = f"{prefix}.{key}" if prefix else key
                schema['fields'].add(full_key)
                
                if value is None:
                    schema['null_counts'][full_key] += 1
                else:
                    value_type = type(value).__name__
                    schema['field_types'][full_key].add(value_type)
                    
                    if isinstance(value, dict):
                        schema['nested_fields'].add(full_key)
                        self._analyze_record(value, schema, full_key)
                    elif isinstance(value, list):
                        schema['array_fields'].add(full_key)
                        if value:  # Analyze first element of array
                            self._analyze_record(value[0], schema, f"{full_key}[0]")
                            
    def set_baseline(self, json_data: List[Dict[str, Any]], source: str = "unknown"):
        """Set baseline schema from initial data."""
        self.baseline_schema = self._extract_schema(json_data)
        self.baseline_schema['source'] = source
        self.baseline_schema['timestamp'] = datetime.now()
        
    def detect_drift(self, json_data: List[Dict[str, Any]], 
                    source: str = "unknown") -> List[AnomalyMetadata]:
        """Detect schema drift compared to baseline."""
        if not self.baseline_schema:
            raise ValueError("Baseline schema not set. Call set_baseline() first.")
            
        current_schema = self._extract_schema(json_data)
        anomalies = []
        
        # Check for missing fields
        baseline_fields = set(self.baseline_schema['fields'])
        current_fields = set(current_schema['fields'])
        
        missing_fields = baseline_fields - current_fields
        new_fields = current_fields - baseline_fields
        
        if missing_fields:
            anomalies.append(AnomalyMetadata(
                source=source,
                timestamp=datetime.now(),
                severity='high',
                anomaly_type='schema_drift',
                description=f"Missing fields: {list(missing_fields)}",
                confidence=1.0
            ))
            
        if new_fields:
            anomalies.append(AnomalyMetadata(
                source=source,
                timestamp=datetime.now(),
                severity='medium',
                anomaly_type='schema_drift',
                description=f"New fields detected: {list(new_fields)}",
                confidence=1.0
            ))
            
        # Check for type changes
        for field in baseline_fields & current_fields:
            baseline_types = set(self.baseline_schema['field_types'].get(field, []))
            current_types = set(current_schema['field_types'].get(field, []))
            
            if baseline_types != current_types:
                anomalies.append(AnomalyMetadata(
                    source=source,
                    timestamp=datetime.now(),
                    severity='high',
                    anomaly_type='schema_drift',
                    description=f"Type change in field '{field}': {baseline_types} -> {current_types}",
                    confidence=1.0
                ))
                
        # Check for significant increase in null values
        total_records = current_schema['total_records']
        for field in baseline_fields & current_fields:
            baseline_null_rate = self.baseline_schema['null_counts'].get(field, 0) / self.baseline_schema['total_records']
            current_null_rate = current_schema['null_counts'].get(field, 0) / total_records
            
            if current_null_rate - baseline_null_rate > self.tolerance:
                anomalies.append(AnomalyMetadata(
                    source=source,
                    timestamp=datetime.now(),
                    severity='medium',
                    anomaly_type='schema_drift',
                    description=f"Significant increase in null values for field '{field}': {baseline_null_rate:.2%} -> {current_null_rate:.2%}",
                    confidence=abs(current_null_rate - baseline_null_rate)
                ))
                
        return anomalies


class VolumeAnomalyDetector:
    """Detects volume anomalies using statistical methods."""
    
    def __init__(self, window_size: int = 24, z_threshold: float = 3.0):
        self.window_size = window_size
        self.z_threshold = z_threshold
        self.volume_history: List[Tuple[datetime, int, str]] = []
        self.isolation_forest = IsolationForest(contamination=0.1, random_state=42)
        self.is_fitted = False
        
    def add_volume_data(self, timestamp: datetime, count: int, source: str):
        """Add volume data point to history."""
        self.volume_history.append((timestamp, count, source))
        
        # Keep only recent history
        if len(self.volume_history) > self.window_size * 2:
            self.volume_history = self.volume_history[-self.window_size:]
            
    def _calculate_z_score(self, current_value: float, historical_values: List[float]) -> float:
        """Calculate Z-score for anomaly detection."""
        if len(historical_values) < 2:
            return 0.0
            
        mean_val = np.mean(historical_values)
        std_val = np.std(historical_values)
        
        if std_val == 0:
            return 0.0
            
        return abs(current_value - mean_val) / std_val
    
    def detect_volume_anomalies(self, timestamp: datetime, count: int, 
                              source: str) -> List[AnomalyMetadata]:
        """Detect volume anomalies using multiple statistical methods."""
        anomalies = []
        
        # Add current data point
        self.add_volume_data(timestamp, count, source)
        
        # Need minimum history for detection
        if len(self.volume_history) < 5:
            return anomalies
            
        # Get historical values for this source
        source_history = [(ts, cnt) for ts, cnt, src in self.volume_history if src == source]
        
        if len(source_history) < 3:
            return anomalies
            
        historical_counts = [cnt for _, cnt in source_history[:-1]]  # Exclude current
        current_count = count
        
        # Z-score based detection
        z_score = self._calculate_z_score(current_count, historical_counts)
        
        if z_score > self.z_threshold:
            severity = 'high' if z_score > self.z_threshold * 1.5 else 'medium'
            anomalies.append(AnomalyMetadata(
                source=source,
                timestamp=timestamp,
                severity=severity,
                anomaly_type='volume_spike',
                description=f"Volume anomaly detected: {current_count} (Z-score: {z_score:.2f})",
                confidence=min(z_score / self.z_threshold, 1.0)
            ))
            
        # Isolation Forest detection (if enough data)
        if len(source_history) >= 10:
            try:
                # Prepare features: [count, hour_of_day, day_of_week]
                features = []
                for ts, cnt in source_history:
                    features.append([
                        cnt,
                        ts.hour,
                        ts.weekday()
                    ])
                    
                features_array = np.array(features)
                
                # Fit or update model
                if not self.is_fitted:
                    self.isolation_forest.fit(features_array[:-1])  # Exclude current
                    self.is_fitted = True
                    
                # Predict anomaly for current data point
                current_features = np.array([[
                    current_count,
                    timestamp.hour,
                    timestamp.weekday()
                ]]).reshape(1, -1)
                
                anomaly_score = self.isolation_forest.decision_function(current_features)[0]
                is_anomaly = self.isolation_forest.predict(current_features)[0] == -1
                
                if is_anomaly:
                    severity = 'high' if anomaly_score < -0.5 else 'medium'
                    anomalies.append(AnomalyMetadata(
                        source=source,
                        timestamp=timestamp,
                        severity=severity,
                        anomaly_type='volume_anomaly',
                        description=f"Isolation Forest detected volume anomaly: {current_count} (score: {anomaly_score:.3f})",
                        confidence=abs(anomaly_score)
                    ))
                    
            except Exception as e:
                logging.warning(f"Isolation Forest detection failed: {e}")
                
        return anomalies


class TelemetryAnomalyDetector:
    """Main class combining schema drift and volume anomaly detection."""
    
    def __init__(self, schema_tolerance: float = 0.1, volume_window: int = 24, 
                 z_threshold: float = 3.0):
        self.schema_detector = SchemaDriftDetector(tolerance=schema_tolerance)
        self.volume_detector = VolumeAnomalyDetector(window_size=volume_window, 
                                                   z_threshold=z_threshold)
        self.logger = logging.getLogger(__name__)
        
    def set_baseline_schema(self, json_data: List[Dict[str, Any]], source: str = "unknown"):
        """Set baseline schema for drift detection."""
        self.schema_detector.set_baseline(json_data, source)
        
    def analyze_batch(self, json_data: List[Dict[str, Any]], 
                     source: str = "unknown", 
                     timestamp: Optional[datetime] = None) -> List[AnomalyMetadata]:
        """Analyze a batch of JSON telemetry data for anomalies."""
        if timestamp is None:
            timestamp = datetime.now()
            
        all_anomalies = []
        
        # Schema drift detection
        try:
            schema_anomalies = self.schema_detector.detect_drift(json_data, source)
            all_anomalies.extend(schema_anomalies)
        except ValueError as e:
            self.logger.warning(f"Schema drift detection skipped: {e}")
            
        # Volume anomaly detection
        volume_anomalies = self.volume_detector.detect_volume_anomalies(
            timestamp, len(json_data), source
        )
        all_anomalies.extend(volume_anomalies)
        
        return all_anomalies
        
    def get_anomaly_summary(self, anomalies: List[AnomalyMetadata]) -> Dict[str, Any]:
        """Generate summary statistics for detected anomalies."""
        if not anomalies:
            return {"total": 0, "by_severity": {}, "by_type": {}}
            
        severity_counts = Counter(a.severity for a in anomalies)
        type_counts = Counter(a.anomaly_type for a in anomalies)
        
        return {
            "total": len(anomalies),
            "by_severity": dict(severity_counts),
            "by_type": dict(type_counts),
            "sources": list(set(a.source for a in anomalies)),
            "time_range": {
                "start": min(a.timestamp for a in anomalies).isoformat(),
                "end": max(a.timestamp for a in anomalies).isoformat()
            }
        }
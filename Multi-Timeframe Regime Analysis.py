def detect_multi_timeframe_regimes(ticker):
    """
    Institutional approach: Check regimes across multiple timeframes
    
    Alignment = Strong signal
    Conflict = Caution/reduce size
    """
    regimes = {}
    
    # Short-term (50 days)
    short_detector = InstitutionalRegimeDetector(lookback_days=50)
    # ... train and predict
    regimes['short_term'] = short_detector.predict_current_regime(ticker)
    
    # Medium-term (150 days)
    med_detector = InstitutionalRegimeDetector(lookback_days=150)
    regimes['medium_term'] = med_detector.predict_current_regime(ticker)
    
    # Check alignment
    alignment_score = calculate_regime_alignment(regimes)
    
    return {
        'regimes': regimes,
        'alignment_score': alignment_score,
        'recommendation': 'proceed' if alignment_score > 0.7 else 'reduce_size'
    }
"""
Market Regime Detection Engine
Implements HMM-based regime classification used by institutional traders
Based on QuantStart research + Renaissance Technologies methodologies
"""

import numpy as np
import pandas as pd
from hmmlearn import hmm
import yfinance as yf
from datetime import datetime, timedelta

class InstitutionalRegimeDetector:
    """
    Detects market regimes using Hidden Markov Models
    
    Regime Types:
    - State 0: Low volatility / Trending (bullish conditions)
    - State 1: High volatility / Ranging (defensive positioning)
    - State 2: Crisis/Crash (stand aside)
    
    Based on: QuantStart HMM research + TradingAgents framework
    """
    
    def __init__(self, n_components=2, lookback_days=50):
        """
        Args:
            n_components: Number of hidden states (2-3 recommended)
            lookback_days: Historical data for regime prediction
        """
        self.n_components = n_components
        self.lookback_days = lookback_days
        self.model = None
        self.regime_characteristics = {}
        
    def fetch_market_data(self, ticker="SPY", days=250):
        """Fetch market data for regime training"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        return data
    
    def calculate_features(self, data):
        """
        Calculate features for regime detection
        
        Features used (institutional standard):
        1. Log returns (captures directional momentum)
        2. Realized volatility (intraday range)
        3. Volume ratio (relative to 20-day average)
        """
        # Log returns
        returns = np.log(data['Close'] / data['Close'].shift(1))
        
        # Intraday range (proxy for realized volatility)
        range_pct = (data['High'] - data['Low']) / data['Close']
        
        # Volume ratio
        volume_ratio = data['Volume'] / data['Volume'].rolling(20).mean()
        
        features = pd.DataFrame({
            'returns': returns,
            'range': range_pct,
            'volume_ratio': volume_ratio
        }).dropna()
        
        return features
    
    def train_hmm(self, features):
        """
        Train Gaussian HMM on historical data
        
        Critical Parameters:
        - n_components: 2 (low-vol, high-vol) or 3 (add crisis state)
        - covariance_type: 'full' (captures feature correlations)
        - n_iter: 1000 (ensures convergence)
        """
        self.model = hmm.GaussianHMM(
            n_components=self.n_components,
            covariance_type="full",
            n_iter=1000,
            random_state=42  # Reproducibility
        )
        
        # Fit model
        self.model.fit(features)
        
        # Predict historical states
        hidden_states = self.model.predict(features)
        
        # Characterize each regime
        for state in range(self.n_components):
            state_data = features[hidden_states == state]
            
            self.regime_characteristics[state] = {
                'mean_return': state_data['returns'].mean(),
                'volatility': state_data['returns'].std(),
                'avg_range': state_data['range'].mean(),
                'sample_size': len(state_data),
                'label': self._label_regime(
                    state_data['returns'].mean(),
                    state_data['returns'].std()
                )
            }
        
        return hidden_states
    
    def _label_regime(self, mean_return, volatility):
        """Label regime based on characteristics"""
        if volatility < 0.01:  # Low volatility
            if mean_return > 0:
                return "trending_bullish"
            else:
                return "ranging_low_vol"
        elif volatility < 0.02:  # Medium volatility
            if mean_return > 0:
                return "trending_moderate"
            else:
                return "ranging_medium_vol"
        else:  # High volatility
            if mean_return < -0.01:
                return "crisis_bearish"
            else:
                return "volatile_uncertain"
    
    def predict_current_regime(self, ticker, asset_data=None):
        """
        Predict current market regime
        
        Returns:
            dict with regime info and probabilities
        """
        if asset_data is None:
            # Fetch recent data
            data = self.fetch_market_data(ticker, days=self.lookback_days)
        else:
            data = asset_data
        
        features = self.calculate_features(data)
        
        # Get most recent features
        recent_features = features.iloc[-1:].values
        
        # Predict state
        current_state = self.model.predict(recent_features)[0]
        
        # Get state probabilities
        state_probs = self.model.predict_proba(recent_features)[0]
        
        regime_info = {
            'current_state': int(current_state),
            'regime_label': self.regime_characteristics[current_state]['label'],
            'confidence': float(state_probs[current_state]),
            'state_probabilities': {
                i: float(prob) for i, prob in enumerate(state_probs)
            },
            'regime_characteristics': self.regime_characteristics[current_state],
            'market_conditions': self._describe_conditions(
                features.iloc[-20:],  # Last 20 days
                current_state
            )
        }
        
        return regime_info
    
    def _describe_conditions(self, recent_data, current_state):
        """Generate human-readable market conditions description"""
        recent_return = recent_data['returns'].mean()
        recent_vol = recent_data['returns'].std()
        
        # Calculate technical indicators
        sma_20 = recent_data['returns'].rolling(20).mean().iloc[-1] if len(recent_data) >= 20 else recent_return
        sma_50 = recent_data['returns'].rolling(50).mean().iloc[-1] if len(recent_data) >= 50 else recent_return
        
        conditions = {
            'trend': 'uptrend' if sma_20 > 0 and recent_return > 0 else 
                    'downtrend' if sma_20 < 0 and recent_return < 0 else 
                    'sideways',
            'volatility': 'low' if recent_vol < 0.01 else 
                         'medium' if recent_vol < 0.02 else 
                         'high',
            'momentum': 'positive' if recent_return > 0 else 'negative',
            'suitable_strategies': self._recommend_strategies_for_regime(current_state)
        }
        
        return conditions
    
    def _recommend_strategies_for_regime(self, state):
        """Map regime to suitable strategies"""
        regime_label = self.regime_characteristics[state]['label']
        
        strategy_map = {
            'trending_bullish': ['Trend Following', 'Momentum Breakout'],
            'trending_moderate': ['Trend Following', 'Pullback Trading'],
            'ranging_low_vol': ['Mean Reversion', 'Range Trading'],
            'ranging_medium_vol': ['Mean Reversion'],
            'volatile_uncertain': ['Mean Reversion (tight stops)', 'Stand Aside'],
            'crisis_bearish': ['Stand Aside', 'Defensive Only']
        }
        
        return strategy_map.get(regime_label, ['Stand Aside'])


# Usage in n8n workflow
def detect_regime_for_n8n(ticker="SPY"):
    """
    Wrapper function for n8n Code Node
    
    Returns JSON-serializable regime data
    """
    detector = InstitutionalRegimeDetector(n_components=2)
    
    # Fetch and train on historical data
    data = detector.fetch_market_data(ticker, days=250)
    features = detector.calculate_features(data)
    detector.train_hmm(features)
    
    # Predict current regime
    regime_info = detector.predict_current_regime(ticker, data)
    
    return regime_info


# Example output structure
"""
{
    "current_state": 0,
    "regime_label": "trending_bullish",
    "confidence": 0.87,
    "state_probabilities": {
        "0": 0.87,
        "1": 0.13
    },
    "regime_characteristics": {
        "mean_return": 0.0012,
        "volatility": 0.0089,
        "avg_range": 0.0134,
        "sample_size": 142,
        "label": "trending_bullish"
    },
    "market_conditions": {
        "trend": "uptrend",
        "volatility": "low",
        "momentum": "positive",
        "suitable_strategies": ["Trend Following", "Momentum Breakout"]
    }
}
"""
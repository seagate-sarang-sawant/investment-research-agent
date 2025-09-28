"""
Main Orchestrator for Autonomous Investment Research Agent
Integrates all components: core agent, data sources, workflow patterns
"""

import logging
import json
from datetime import datetime
from typing import Dict, List, Any, Optional
import os
from pathlib import Path

# Import core components
from core_agent import AutonomousInvestmentAgent, Tool
from data_sources import (
    YahooFinanceTool, NewsAnalyzerTool, TechnicalAnalyzerTool, 
    FundamentalAnalyzerTool
)
from workflow_patterns import (
    PromptChainProcessor, SpecialistRouter, EvaluatorOptimizer,
    EarningsSpecialist, NewsSpecialist, MarketSpecialist
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('investment_agent.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SynthesizerTool(Tool):
    """Tool for synthesizing analysis results"""
    
    def __init__(self):
        self.name = "synthesizer"
    
    def execute(self, symbol: str, analysis_components: Dict[str, Any] = None, 
                include_recommendation: bool = True) -> Dict[str, Any]:
        """Synthesize all analysis components into final report"""
        
        if not analysis_components:
            analysis_components = {}
        
        try:
            # Extract data from different analysis components
            basic_data = analysis_components.get('collect_basic_data', {})
            news_analysis = analysis_components.get('analyze_news', {})
            technical_analysis = analysis_components.get('technical_analysis', {})
            fundamental_analysis = analysis_components.get('fundamental_analysis', {})
            peer_comparison = analysis_components.get('peer_comparison', {})
            earnings_analysis = analysis_components.get('earnings_analysis', {})
            
            # Create comprehensive synthesis
            synthesis = {
                'executive_summary': self._create_executive_summary(symbol, analysis_components),
                'key_metrics': self._extract_key_metrics(analysis_components),
                'investment_thesis': self._develop_investment_thesis(analysis_components),
                'risk_assessment': self._assess_risks(analysis_components),
                'opportunities': self._identify_opportunities(analysis_components),
                'valuation_summary': self._summarize_valuation(analysis_components),
                'technical_outlook': self._summarize_technical(analysis_components),
                'sentiment_analysis': self._summarize_sentiment(analysis_components),
                'competitive_position': self._assess_competitive_position(analysis_components)
            }
            
            if include_recommendation:
                synthesis['investment_recommendation'] = self._generate_investment_recommendation(analysis_components)
                synthesis['price_targets'] = self._estimate_price_targets(analysis_components)
                synthesis['risk_rating'] = self._assign_risk_rating(analysis_components)
            
            # Add metadata
            synthesis['synthesis_metadata'] = {
                'components_analyzed': len(analysis_components),
                'data_sources': list(analysis_components.keys()),
                'synthesis_confidence': self._calculate_synthesis_confidence(analysis_components),
                'last_updated': datetime.now().isoformat()
            }
            
            return {
                'symbol': symbol,
                'status': 'success',
                'synthesis': synthesis,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error in synthesis for {symbol}: {e}")
            return {
                'symbol': symbol,
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def _create_executive_summary(self, symbol: str, components: Dict[str, Any]) -> str:
        """Create executive summary from all components"""
        
        summary_parts = [f"Investment analysis for {symbol}:"]
        
        # Basic company info
        basic_data = components.get('collect_basic_data', {})
        if basic_data.get('status') == 'success':
            company_info = basic_data.get('data', {}).get('company_info', {})
            if company_info:
                summary_parts.append(f"{company_info.get('name', symbol)} operates in {company_info.get('sector', 'the market')}")
        
        # Price performance
        if basic_data.get('status') == 'success':
            price_data = basic_data.get('data', {}).get('price_data', {})
            if price_data:
                change_pct = price_data.get('price_change_pct_1d', 0)
                if change_pct > 0:
                    summary_parts.append(f"Stock is up {change_pct:.1f}% today")
                elif change_pct < 0:
                    summary_parts.append(f"Stock is down {abs(change_pct):.1f}% today")
        
        # News sentiment
        news_analysis = components.get('analyze_news', {})
        if news_analysis.get('status') == 'success':
            sentiment_data = news_analysis.get('data', {})
            sentiment_label = sentiment_data.get('sentiment_label', 'neutral')
            summary_parts.append(f"Recent news sentiment is {sentiment_label}")
        
        # Technical outlook
        technical_analysis = components.get('technical_analysis', {})
        if technical_analysis.get('status') == 'success':
            signals = technical_analysis.get('data', {}).get('signals', [])
            if signals:
                summary_parts.append(f"Technical indicators show {len(signals)} key signals")
        
        return ". ".join(summary_parts) + "."
    
    def _extract_key_metrics(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """Extract key financial and market metrics"""
        
        metrics = {}
        
        # Price metrics
        basic_data = components.get('collect_basic_data', {})
        if basic_data.get('status') == 'success':
            price_data = basic_data.get('data', {}).get('price_data', {})
            if price_data:
                metrics.update({
                    'current_price': price_data.get('current_price'),
                    'price_change_1d': price_data.get('price_change_pct_1d'),
                    '52_week_high': price_data.get('high_52w'),
                    '52_week_low': price_data.get('low_52w')
                })
            
            company_info = basic_data.get('data', {}).get('company_info', {})
            if company_info:
                metrics['market_cap'] = company_info.get('market_cap')
        
        # Fundamental metrics
        fundamental_analysis = components.get('fundamental_analysis', {})
        if fundamental_analysis.get('status') == 'success':
            fund_data = fundamental_analysis.get('data', {})
            
            valuation = fund_data.get('valuation_metrics', {})
            if 'PE_ratio' in valuation:
                metrics['pe_ratio'] = valuation['PE_ratio'].get('value')
            
            profitability = fund_data.get('profitability_metrics', {})
            if 'ROE' in profitability:
                metrics['roe'] = profitability['ROE'].get('value')
        
        # Technical metrics
        technical_analysis = components.get('technical_analysis', {})
        if technical_analysis.get('status') == 'success':
            tech_data = technical_analysis.get('data', {})
            
            rsi = tech_data.get('indicators', {}).get('RSI', {})
            if rsi:
                metrics['rsi'] = rsi.get('current_value')
        
        return metrics
    
    def _develop_investment_thesis(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """Develop investment thesis from analysis"""
        
        thesis = {
            'bull_case': [],
            'bear_case': [],
            'key_catalysts': [],
            'investment_horizon': 'medium-term'
        }
        
        # Analyze fundamental strengths
        fundamental_analysis = components.get('fundamental_analysis', {})
        if fundamental_analysis.get('status') == 'success':
            fund_data = fundamental_analysis.get('data', {})
            summary = fund_data.get('analysis_summary', {})
            
            strengths = summary.get('strengths', [])
            weaknesses = summary.get('weaknesses', [])
            
            thesis['bull_case'].extend(strengths)
            thesis['bear_case'].extend(weaknesses)
        
        # Analyze news for catalysts
        news_analysis = components.get('analyze_news', {})
        if news_analysis.get('status') == 'success':
            news_data = news_analysis.get('data', {})
            themes = news_data.get('key_themes', [])
            
            # Convert themes to catalysts
            for theme in themes:
                if theme in ['earnings', 'guidance']:
                    thesis['key_catalysts'].append('Upcoming earnings announcement')
                elif theme in ['acquisition', 'merger']:
                    thesis['key_catalysts'].append('Corporate action activity')
                elif theme in ['product', 'innovation']:
                    thesis['key_catalysts'].append('Product development initiatives')
        
        # Technical momentum
        technical_analysis = components.get('technical_analysis', {})
        if technical_analysis.get('status') == 'success':
            tech_data = technical_analysis.get('data', {})
            trend = tech_data.get('trend_analysis', {})
            
            if trend.get('overall_trend') == 'bullish':
                thesis['bull_case'].append('Positive technical momentum')
            elif trend.get('overall_trend') == 'bearish':
                thesis['bear_case'].append('Negative technical momentum')
        
        return thesis
    
    def _assess_risks(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """Assess investment risks from analysis"""
        
        risks = {
            'risk_level': 'medium',
            'key_risks': [],
            'risk_factors': {
                'market_risk': 'medium',
                'company_risk': 'medium',
                'sector_risk': 'medium',
                'liquidity_risk': 'low'
            }
        }
        
        # Company-specific risks from fundamentals
        fundamental_analysis = components.get('fundamental_analysis', {})
        if fundamental_analysis.get('status') == 'success':
            fund_data = fundamental_analysis.get('data', {})
            
            # Check debt levels
            health = fund_data.get('financial_health', {})
            if 'debt_to_equity' in health:
                debt_ratio = health['debt_to_equity'].get('value', 0)
                if debt_ratio > 1.0:
                    risks['key_risks'].append('High debt levels')
                    risks['risk_factors']['company_risk'] = 'high'
        
        # Market risks from technical analysis
        technical_analysis = components.get('technical_analysis', {})
        if technical_analysis.get('status') == 'success':
            tech_data = technical_analysis.get('data', {})
            
            # Check volatility indicators
            bb_data = tech_data.get('indicators', {}).get('BB', {})
            if bb_data and bb_data.get('position') in ['above_upper_band', 'below_lower_band']:
                risks['key_risks'].append('High price volatility')
                risks['risk_factors']['market_risk'] = 'high'
        
        # News-based risks
        news_analysis = components.get('analyze_news', {})
        if news_analysis.get('status') == 'success':
            news_data = news_analysis.get('data', {})
            
            if news_data.get('sentiment_label') == 'negative':
                risks['key_risks'].append('Negative news sentiment')
        
        # Calculate overall risk level
        risk_scores = list(risks['risk_factors'].values())
        high_risks = risk_scores.count('high')
        medium_risks = risk_scores.count('medium')
        
        if high_risks >= 2:
            risks['risk_level'] = 'high'
        elif high_risks >= 1 or medium_risks >= 3:
            risks['risk_level'] = 'medium'
        else:
            risks['risk_level'] = 'low'
        
        return risks
    
    def _identify_opportunities(self, components: Dict[str, Any]) -> List[str]:
        """Identify investment opportunities"""
        
        opportunities = []
        
        # Growth opportunities from fundamentals
        fundamental_analysis = components.get('fundamental_analysis', {})
        if fundamental_analysis.get('status') == 'success':
            fund_data = fundamental_analysis.get('data', {})
            
            growth = fund_data.get('growth_metrics', {})
            if 'revenue_growth' in growth:
                rev_growth = growth['revenue_growth'].get('value', 0)
                if rev_growth > 10:
                    opportunities.append('Strong revenue growth trajectory')
        
        # Technical opportunities
        technical_analysis = components.get('technical_analysis', {})
        if technical_analysis.get('status') == 'success':
            tech_data = technical_analysis.get('data', {})
            
            signals = tech_data.get('signals', [])
            for signal in signals:
                if 'buying opportunity' in signal.lower():
                    opportunities.append('Technical buying opportunity identified')
                    break
        
        # News-driven opportunities
        news_analysis = components.get('analyze_news', {})
        if news_analysis.get('status') == 'success':
            news_data = news_analysis.get('data', {})
            
            themes = news_data.get('key_themes', [])
            if 'innovation' in themes:
                opportunities.append('Innovation initiatives driving growth')
            if 'partnership' in themes:
                opportunities.append('Strategic partnerships expanding market reach')
        
        return opportunities
    
    def _summarize_valuation(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize valuation analysis"""
        
        valuation = {
            'valuation_level': 'fair',
            'key_metrics': {},
            'valuation_rationale': []
        }
        
        fundamental_analysis = components.get('fundamental_analysis', {})
        if fundamental_analysis.get('status') == 'success':
            fund_data = fundamental_analysis.get('data', {})
            
            val_metrics = fund_data.get('valuation_metrics', {})
            
            if 'PE_ratio' in val_metrics:
                pe_data = val_metrics['PE_ratio']
                pe_value = pe_data.get('value', 0)
                valuation['key_metrics']['PE'] = pe_value
                
                if pe_value > 0:
                    if pe_value < 15:
                        valuation['valuation_level'] = 'undervalued'
                        valuation['valuation_rationale'].append('Low P/E ratio suggests undervaluation')
                    elif pe_value > 25:
                        valuation['valuation_level'] = 'overvalued'
                        valuation['valuation_rationale'].append('High P/E ratio suggests overvaluation')
            
            if 'PEG_ratio' in val_metrics:
                peg_data = val_metrics['PEG_ratio']
                peg_value = peg_data.get('value', 0)
                valuation['key_metrics']['PEG'] = peg_value
                
                if peg_value > 0:
                    if peg_value < 1:
                        valuation['valuation_rationale'].append('PEG ratio indicates good value relative to growth')
                    elif peg_value > 1.5:
                        valuation['valuation_rationale'].append('PEG ratio suggests premium valuation')
        
        return valuation
    
    def _summarize_technical(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize technical analysis"""
        
        technical = {
            'trend': 'neutral',
            'momentum': 'neutral',
            'key_levels': {},
            'signals': []
        }
        
        technical_analysis = components.get('technical_analysis', {})
        if technical_analysis.get('status') == 'success':
            tech_data = technical_analysis.get('data', {})
            
            # Trend analysis
            trend_data = tech_data.get('trend_analysis', {})
            if trend_data.get('overall_trend'):
                technical['trend'] = trend_data['overall_trend']
            
            # Support and resistance
            sr_data = tech_data.get('support_resistance', {})
            if sr_data:
                technical['key_levels'] = {
                    'support': sr_data.get('support_level'),
                    'resistance': sr_data.get('resistance_level'),
                    'current': sr_data.get('current_price')
                }
            
            # Momentum indicators
            indicators = tech_data.get('indicators', {})
            if 'RSI' in indicators:
                rsi_signal = indicators['RSI'].get('signal', 'neutral')
                if rsi_signal in ['overbought', 'oversold']:
                    technical['momentum'] = rsi_signal
            
            # Collect signals
            technical['signals'] = tech_data.get('signals', [])
        
        return technical
    
    def _summarize_sentiment(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize sentiment analysis"""
        
        sentiment = {
            'overall_sentiment': 'neutral',
            'sentiment_score': 0.0,
            'news_volume': 'normal',
            'key_themes': []
        }
        
        news_analysis = components.get('analyze_news', {})
        if news_analysis.get('status') == 'success':
            news_data = news_analysis.get('data', {})
            
            sentiment.update({
                'overall_sentiment': news_data.get('sentiment_label', 'neutral'),
                'sentiment_score': news_data.get('sentiment_score', 0.0),
                'news_volume': 'high' if news_data.get('total_articles', 0) > 20 else 'normal',
                'key_themes': news_data.get('key_themes', [])
            })
        
        return sentiment
    
    def _assess_competitive_position(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """Assess competitive position"""
        
        position = {
            'competitive_strength': 'average',
            'market_position': 'established',
            'competitive_advantages': [],
            'competitive_threats': []
        }
        
        # This would typically involve peer comparison data
        peer_comparison = components.get('peer_comparison', {})
        if peer_comparison.get('status') == 'success':
            # Placeholder for peer comparison logic
            position['competitive_strength'] = 'above_average'
            position['competitive_advantages'].append('Strong market position relative to peers')
        
        # Infer from company info
        basic_data = components.get('collect_basic_data', {})
        if basic_data.get('status') == 'success':
            company_info = basic_data.get('data', {}).get('company_info', {})
            market_cap = company_info.get('market_cap', 0)
            
            if market_cap > 10_000_000_000:  # $10B+
                position['market_position'] = 'large_cap_leader'
            elif market_cap > 2_000_000_000:  # $2B+
                position['market_position'] = 'mid_cap_player'
            else:
                position['market_position'] = 'small_cap_company'
        
        return position
    
    def _generate_investment_recommendation(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """Generate investment recommendation"""
        
        recommendation = {
            'action': 'HOLD',
            'confidence': 0.6,
            'rationale': [],
            'time_horizon': 'medium-term',
            'position_sizing': 'moderate'
        }
        
        positive_factors = 0
        negative_factors = 0
        
        # Analyze fundamental recommendation
        fundamental_analysis = components.get('fundamental_analysis', {})
        if fundamental_analysis.get('status') == 'success':
            fund_data = fundamental_analysis.get('data', {})
            summary = fund_data.get('analysis_summary', {})
            
            fund_recommendation = summary.get('recommendation', '')
            if 'BUY' in fund_recommendation.upper():
                positive_factors += 2
                recommendation['rationale'].append('Strong fundamental metrics support investment')
            elif 'SELL' in fund_recommendation.upper():
                negative_factors += 2
                recommendation['rationale'].append('Fundamental concerns suggest caution')
        
        # Analyze technical signals
        technical_analysis = components.get('technical_analysis', {})
        if technical_analysis.get('status') == 'success':
            tech_data = technical_analysis.get('data', {})
            
            trend = tech_data.get('trend_analysis', {})
            if trend.get('overall_trend') == 'bullish':
                positive_factors += 1
                recommendation['rationale'].append('Positive technical momentum')
            elif trend.get('overall_trend') == 'bearish':
                negative_factors += 1
                recommendation['rationale'].append('Negative technical momentum')
        
        # Analyze sentiment
        news_analysis = components.get('analyze_news', {})
        if news_analysis.get('status') == 'success':
            news_data = news_analysis.get('data', {})
            
            sentiment_label = news_data.get('sentiment_label', 'neutral')
            if sentiment_label == 'positive':
                positive_factors += 1
                recommendation['rationale'].append('Positive news sentiment')
            elif sentiment_label == 'negative':
                negative_factors += 1
                recommendation['rationale'].append('Negative news sentiment')
        
        # Determine recommendation
        net_score = positive_factors - negative_factors
        
        if net_score >= 2:
            recommendation['action'] = 'BUY'
            recommendation['confidence'] = min(0.9, 0.6 + (net_score * 0.1))
        elif net_score <= -2:
            recommendation['action'] = 'SELL'
            recommendation['confidence'] = min(0.9, 0.6 + (abs(net_score) * 0.1))
        else:
            recommendation['action'] = 'HOLD'
            recommendation['confidence'] = 0.6
        
        return recommendation
    
    def _estimate_price_targets(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """Estimate price targets"""
        
        targets = {
            'current_price': 0,
            'target_price': 0,
            'upside_potential': 0,
            'price_range': {'low': 0, 'high': 0}
        }
        
        # Get current price
        basic_data = components.get('collect_basic_data', {})
        if basic_data.get('status') == 'success':
            price_data = basic_data.get('data', {}).get('price_data', {})
            current_price = price_data.get('current_price', 0)
            targets['current_price'] = current_price
            
            if current_price > 0:
                # Simple target estimation (in practice, this would be more sophisticated)
                high_52w = price_data.get('high_52w', current_price)
                low_52w = price_data.get('low_52w', current_price)
                
                # Estimate target as midpoint between current and 52w high
                target_price = (current_price + high_52w) / 2
                targets['target_price'] = target_price
                targets['upside_potential'] = ((target_price / current_price) - 1) * 100
                
                # Price range estimation
                targets['price_range'] = {
                    'low': low_52w * 1.1,  # 10% above 52w low
                    'high': high_52w * 0.9  # 10% below 52w high
                }
        
        return targets
    
    def _assign_risk_rating(self, components: Dict[str, Any]) -> str:
        """Assign risk rating"""
        
        risk_factors = 0
        
        # Check fundamental risks
        fundamental_analysis = components.get('fundamental_analysis', {})
        if fundamental_analysis.get('status') == 'success':
            fund_data = fundamental_analysis.get('data', {})
            
            # High debt
            health = fund_data.get('financial_health', {})
            if 'debt_to_equity' in health:
                debt_ratio = health['debt_to_equity'].get('value', 0)
                if debt_ratio > 1.0:
                    risk_factors += 1
            
            # Low profitability
            profitability = fund_data.get('profitability_metrics', {})
            if 'ROE' in profitability:
                roe = profitability['ROE'].get('value', 0)
                if roe < 10:
                    risk_factors += 1
        
        # Check technical risks
        technical_analysis = components.get('technical_analysis', {})
        if technical_analysis.get('status') == 'success':
            tech_data = technical_analysis.get('data', {})
            
            # High volatility
            bb_data = tech_data.get('indicators', {}).get('BB', {})
            if bb_data and bb_data.get('position') in ['above_upper_band', 'below_lower_band']:
                risk_factors += 1
        
        # Check sentiment risks
        news_analysis = components.get('analyze_news', {})
        if news_analysis.get('status') == 'success':
            news_data = news_analysis.get('data', {})
            
            if news_data.get('sentiment_label') == 'negative':
                risk_factors += 1
        
        # Assign rating
        if risk_factors >= 3:
            return 'HIGH'
        elif risk_factors >= 2:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def _calculate_synthesis_confidence(self, components: Dict[str, Any]) -> float:
        """Calculate confidence in synthesis"""
        
        successful_components = [comp for comp in components.values() 
                               if comp.get('status') == 'success']
        
        if not components:
            return 0.0
        
        base_confidence = len(successful_components) / len(components)
        
        # Boost confidence if key components are present
        key_components = ['collect_basic_data', 'fundamental_analysis', 'technical_analysis']
        key_present = sum(1 for key in key_components if key in components and 
                         components[key].get('status') == 'success')
        
        confidence_boost = (key_present / len(key_components)) * 0.2
        
        return min(1.0, base_confidence + confidence_boost)
    
    def get_description(self) -> str:
        return "Synthesizes all analysis components into comprehensive investment report"

class PeerAnalyzerTool(Tool):
    """Tool for peer comparison analysis"""
    
    def __init__(self):
        self.name = "peer_analyzer"
    
    def execute(self, symbol: str, comparison_metrics: List[str] = None) -> Dict[str, Any]:
        """Execute peer comparison analysis"""
        
        if comparison_metrics is None:
            comparison_metrics = ['valuation', 'growth', 'profitability']
        
        try:
            # Simulate peer comparison (in practice, this would fetch real peer data)
            peer_analysis = {
                'peer_group': [f'PEER{i}' for i in range(1, 4)],
                'relative_valuation': {
                    'pe_percentile': 65,  # 65th percentile
                    'pb_percentile': 45,
                    'ev_ebitda_percentile': 70
                },
                'relative_growth': {
                    'revenue_growth_rank': 2,  # 2nd out of 4
                    'earnings_growth_rank': 3
                },
                'relative_profitability': {
                    'roe_percentile': 80,
                    'roa_percentile': 75,
                    'margin_percentile': 60
                },
                'competitive_position': 'above_average',
                'peer_sentiment': 'mixed'
            }
            
            return {
                'symbol': symbol,
                'status': 'success',
                'data': peer_analysis,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error in peer analysis for {symbol}: {e}")
            return {
                'symbol': symbol,
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def get_description(self) -> str:
        return "Compares stock performance and metrics with industry peers"

class EarningsAnalyzerTool(Tool):
    """Tool for earnings analysis"""
    
    def __init__(self):
        self.name = "earnings_analyzer"
    
    def execute(self, symbol: str, quarters: int = 4) -> Dict[str, Any]:
        """Execute earnings analysis"""
        
        try:
            # Simulate earnings analysis
            earnings_analysis = {
                'earnings_trend': 'improving',
                'eps_history': [1.20, 1.35, 1.42, 1.58],  # Last 4 quarters
                'revenue_history': [1200, 1350, 1420, 1580],  # In millions
                'earnings_surprise': {
                    'last_quarter': 0.05,  # Beat by $0.05
                    'surprise_rate': 0.75  # Beat 3 out of 4 quarters
                },
                'guidance': {
                    'next_quarter_eps': 1.65,
                    'full_year_eps': 6.20,
                    'guidance_direction': 'raised'
                },
                'earnings_quality': {
                    'recurring_earnings': 0.85,
                    'cash_conversion': 0.92
                },
                'analyst_estimates': {
                    'consensus_eps': 1.62,
                    'high_estimate': 1.70,
                    'low_estimate': 1.55,
                    'num_analysts': 12
                }
            }
            
            return {
                'symbol': symbol,
                'status': 'success',
                'data': earnings_analysis,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error in earnings analysis for {symbol}: {e}")
            return {
                'symbol': symbol,
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def get_description(self) -> str:
        return "Analyzes earnings trends, surprises, and analyst estimates"

class InvestmentResearchOrchestrator:
    """Main orchestrator for the autonomous investment research agent"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        
        # Initialize core agent
        self.agent = AutonomousInvestmentAgent(config)
        
        # Initialize workflow processors
        self.prompt_chain = PromptChainProcessor()
        self.router = SpecialistRouter()
        self.evaluator = EvaluatorOptimizer()
        
        # Initialize and register tools
        self._setup_tools()
        
        # Initialize and register specialists
        self._setup_specialists()
        
        logger.info("Investment Research Orchestrator initialized")
    
    def _setup_tools(self):
        """Setup and register all tools"""
        
        # Data collection tools
        self.agent.register_tool('yahoo_finance', YahooFinanceTool())
        self.agent.register_tool('news_analyzer', NewsAnalyzerTool(
            news_api_key=self.config.get('news_api_key')
        ))
        
        # Analysis tools
        self.agent.register_tool('technical_analyzer', TechnicalAnalyzerTool())
        self.agent.register_tool('fundamental_analyzer', FundamentalAnalyzerTool())
        self.agent.register_tool('peer_analyzer', PeerAnalyzerTool())
        self.agent.register_tool('earnings_analyzer', EarningsAnalyzerTool())
        
        # Synthesis tool
        self.agent.register_tool('synthesizer', SynthesizerTool())
        
        logger.info("All tools registered successfully")
    
    def _setup_specialists(self):
        """Setup and register specialist analyzers"""
        
        # Register earnings specialist
        earnings_specialist = EarningsSpecialist()
        self.router.register_specialist(
            'earnings_specialist',
            earnings_specialist,
            {
                'analysis_types': ['earnings', 'financial'],
                'keywords': ['earnings', 'eps', 'revenue', 'guidance'],
                'focus_areas': ['earnings_analysis', 'financial_performance']
            }
        )
        
        # Register news specialist
        news_specialist = NewsSpecialist()
        self.router.register_specialist(
            'news_specialist',
            news_specialist,
            {
                'analysis_types': ['news', 'sentiment'],
                'keywords': ['news', 'sentiment', 'media', 'coverage'],
                'focus_areas': ['sentiment_analysis', 'news_impact']
            }
        )
        
        # Register market specialist
        market_specialist = MarketSpecialist()
        self.router.register_specialist(
            'market_specialist',
            market_specialist,
            {
                'analysis_types': ['technical', 'market'],
                'keywords': ['technical', 'chart', 'trend', 'momentum'],
                'focus_areas': ['technical_analysis', 'market_trends']
            }
        )
        
        logger.info("All specialists registered successfully")
    
    def research_stock(self, symbol: str, objectives: List[str] = None, 
                      use_prompt_chaining: bool = True, use_routing: bool = True,
                      use_optimization: bool = True) -> Dict[str, Any]:
        """
        Main method to research a stock using all agentic capabilities
        
        Args:
            symbol: Stock symbol to research
            objectives: List of research objectives
            use_prompt_chaining: Whether to use prompt chaining for news analysis
            use_routing: Whether to use specialist routing
            use_optimization: Whether to use evaluator-optimizer pattern
        """
        
        if objectives is None:
            objectives = [
                "Analyze investment potential",
                "Assess risk-reward profile",
                "Provide actionable recommendations"
            ]
        
        logger.info(f"Starting comprehensive research for {symbol}")
        logger.info(f"Objectives: {objectives}")
        
        research_results = {
            'symbol': symbol,
            'objectives': objectives,
            'workflow_results': {},
            'final_analysis': {},
            'execution_summary': {},
            'timestamp': datetime.now().isoformat()
        }
        
        try:
            # Step 1: Core agent autonomous research
            logger.info("Step 1: Executing core autonomous research")
            core_results = self.agent.research_stock(symbol, objectives)
            research_results['workflow_results']['core_analysis'] = core_results
            
            # Step 2: Prompt chaining for news analysis (if enabled and news data available)
            if use_prompt_chaining:
                logger.info("Step 2: Executing prompt chaining workflow")
                news_data = self._extract_news_data(core_results)
                if news_data:
                    chain_results = self.prompt_chain.execute_chain(symbol, news_data)
                    research_results['workflow_results']['prompt_chaining'] = chain_results
            
            # Step 3: Specialist routing (if enabled)
            if use_routing:
                logger.info("Step 3: Executing specialist routing")
                routing_request = {
                    'type': 'comprehensive',
                    'focus': ['earnings', 'technical', 'sentiment'],
                    'objectives': objectives,
                    'symbol': symbol
                }
                routing_results = self.router.route_analysis(symbol, routing_request)
                research_results['workflow_results']['specialist_routing'] = routing_results
            
            # Step 4: Combine all analyses
            logger.info("Step 4: Combining all analyses")
            combined_analysis = self._combine_all_analyses(research_results['workflow_results'])
            
            # Step 5: Evaluator-optimizer (if enabled)
            if use_optimization:
                logger.info("Step 5: Executing evaluator-optimizer")
                optimization_context = {
                    'objectives': objectives,
                    'symbol': symbol,
                    'analysis_type': 'comprehensive'
                }
                optimized_results = self.evaluator.evaluate_and_optimize(
                    combined_analysis, optimization_context
                )
                research_results['workflow_results']['optimization'] = optimized_results
                research_results['final_analysis'] = optimized_results['optimized_analysis']
            else:
                research_results['final_analysis'] = combined_analysis
            
            # Step 6: Create execution summary
            research_results['execution_summary'] = self._create_execution_summary(research_results)
            
            logger.info(f"Research completed successfully for {symbol}")
            
            return research_results
            
        except Exception as e:
            logger.error(f"Error in orchestrated research for {symbol}: {e}")
            research_results['error'] = str(e)
            research_results['status'] = 'error'
            return research_results
    
    def _extract_news_data(self, core_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract news data from core analysis results"""
        
        try:
            analysis_components = core_results.get('analysis_components', {})
            news_analysis = analysis_components.get('analyze_news', {})
            
            if news_analysis.get('status') == 'success':
                news_data = news_analysis.get('data', {})
                articles_summary = news_data.get('articles_summary', [])
                
                # Convert article summaries to format expected by prompt chain
                news_articles = []
                for i, article in enumerate(articles_summary):
                    news_articles.append({
                        'title': article.get('title', ''),
                        'description': f"Published by {article.get('source', 'Unknown')} on {article.get('published_at', '')}",
                        'content': '. '.join(article.get('key_points', [])),
                        'source': article.get('source', 'Unknown'),
                        'published_at': article.get('published_at', ''),
                        'url': f"https://example.com/article_{i}"
                    })
                
                return news_articles
        
        except Exception as e:
            logger.warning(f"Could not extract news data: {e}")
        
        return []
    
    def _combine_all_analyses(self, workflow_results: Dict[str, Any]) -> Dict[str, Any]:
        """Combine results from all workflow patterns"""
        
        combined = {
            'executive_summary': '',
            'key_insights': [],
            'recommendations': [],
            'risk_assessment': {},
            'opportunities': [],
            'market_outlook': {},
            'confidence_metrics': {},
            'data_sources': []
        }
        
        # Extract from core analysis
        core_analysis = workflow_results.get('core_analysis', {})
        if 'analysis_components' in core_analysis:
            synthesis_data = core_analysis['analysis_components'].get('synthesize_analysis', {})
            if synthesis_data.get('status') == 'success':
                synthesis = synthesis_data.get('synthesis', {})
                
                combined['executive_summary'] = synthesis.get('executive_summary', '')
                combined['key_insights'].extend(synthesis.get('investment_thesis', {}).get('bull_case', []))
                combined['recommendations'].extend(synthesis.get('investment_recommendation', {}).get('rationale', []))
                combined['risk_assessment'] = synthesis.get('risk_assessment', {})
                combined['opportunities'] = synthesis.get('opportunities', [])
                combined['market_outlook'] = synthesis.get('technical_outlook', {})
        
        # Extract from prompt chaining
        prompt_chain_results = workflow_results.get('prompt_chaining', {})
        if prompt_chain_results.get('status') == 'success':
            final_result = prompt_chain_results.get('final_result', {})
            
            combined['key_insights'].extend(final_result.get('key_insights', []))
            combined['recommendations'].extend(final_result.get('recommendations', []))
            combined['opportunities'].extend(final_result.get('opportunities', []))
            
            # Update executive summary with news insights
            if final_result.get('executive_summary'):
                combined['executive_summary'] += f" {final_result['executive_summary']}"
        
        # Extract from specialist routing
        routing_results = workflow_results.get('specialist_routing', {})
        if routing_results.get('status') == 'success':
            combined_analysis = routing_results.get('combined_analysis', {})
            
            combined['key_insights'].extend(combined_analysis.get('key_insights', []))
            combined['recommendations'].extend(combined_analysis.get('recommendations', []))
            
            # Add specialist confidence
            routing_summary = routing_results.get('routing_summary', {})
            combined['confidence_metrics']['specialist_success_rate'] = (
                routing_summary.get('successful_analyses', 0) / 
                max(1, routing_summary.get('total_specialists', 1))
            )
        
        # Remove duplicates and limit lists
        combined['key_insights'] = list(set(combined['key_insights']))[:10]
        combined['recommendations'] = list(set(combined['recommendations']))[:10]
        combined['opportunities'] = list(set(combined['opportunities']))[:10]
        
        # Add data sources
        combined['data_sources'] = list(workflow_results.keys())
        
        return combined
    
    def _create_execution_summary(self, research_results: Dict[str, Any]) -> Dict[str, Any]:
        """Create summary of execution process"""
        
        workflow_results = research_results.get('workflow_results', {})
        
        summary = {
            'workflows_executed': list(workflow_results.keys()),
            'total_workflows': len(workflow_results),
            'successful_workflows': 0,
            'execution_time_estimate': 0,
            'data_quality_score': 0,
            'overall_confidence': 0,
            'key_achievements': [],
            'areas_for_improvement': []
        }
        
        # Count successful workflows
        for workflow_name, workflow_result in workflow_results.items():
            if workflow_result.get('status') == 'success':
                summary['successful_workflows'] += 1
        
        # Calculate success rate
        success_rate = summary['successful_workflows'] / max(1, summary['total_workflows'])
        
        # Estimate execution time (simplified)
        summary['execution_time_estimate'] = summary['total_workflows'] * 30  # 30 seconds per workflow
        
        # Calculate data quality score
        if 'core_analysis' in workflow_results:
            core_meta = workflow_results['core_analysis'].get('meta', {})
            summary['data_quality_score'] = core_meta.get('quality_score', 0.5)
        
        # Calculate overall confidence
        summary['overall_confidence'] = success_rate * 0.7 + summary['data_quality_score'] * 0.3
        
        # Identify achievements
        if success_rate >= 0.8:
            summary['key_achievements'].append('High workflow success rate achieved')
        
        if 'prompt_chaining' in workflow_results:
            summary['key_achievements'].append('Advanced news analysis completed')
        
        if 'specialist_routing' in workflow_results:
            summary['key_achievements'].append('Multi-specialist analysis integrated')
        
        if 'optimization' in workflow_results:
            opt_results = workflow_results['optimization']
            improvement = opt_results.get('improvement_achieved', 0)
            if improvement > 0.1:
                summary['key_achievements'].append(f'Analysis quality improved by {improvement:.1%}')
        
        # Identify areas for improvement
        if success_rate < 0.7:
            summary['areas_for_improvement'].append('Improve workflow reliability')
        
        if summary['data_quality_score'] < 0.6:
            summary['areas_for_improvement'].append('Enhance data quality and coverage')
        
        return summary
    
    def get_agent_learning_summary(self, symbol: str = None) -> Dict[str, Any]:
        """Get learning summary from the agent"""
        return self.agent.get_learning_summary(symbol)
    
    def save_research_report(self, research_results: Dict[str, Any], 
                           output_path: str = None) -> str:
        """Save research report to file"""
        
        if output_path is None:
            symbol = research_results.get('symbol', 'UNKNOWN')
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = f"research_report_{symbol}_{timestamp}.json"
        
        try:
            with open(output_path, 'w') as f:
                json.dump(research_results, f, indent=2, default=str)
            
            logger.info(f"Research report saved to {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error saving research report: {e}")
            return ""

def main():
    """Main function for testing the orchestrator"""
    
    # Configuration
    config = {
        'news_api_key': os.getenv('NEWS_API_KEY'),  # Optional
        'max_iterations': 3,
        'quality_threshold': 0.8
    }
    
    # Initialize orchestrator
    orchestrator = InvestmentResearchOrchestrator(config)
    
    # Test with a sample stock
    test_symbol = "AAPL"
    test_objectives = [
        "Analyze current valuation and growth prospects",
        "Assess technical momentum and entry points",
        "Evaluate news sentiment and market positioning",
        "Provide investment recommendation with risk assessment"
    ]
    
    print(f"Starting autonomous investment research for {test_symbol}")
    print("=" * 60)
    
    # Execute research
    results = orchestrator.research_stock(
        symbol=test_symbol,
        objectives=test_objectives,
        use_prompt_chaining=True,
        use_routing=True,
        use_optimization=True
    )
    
    # Display results summary
    print(f"\nResearch completed for {test_symbol}")
    print(f"Status: {'Success' if 'error' not in results else 'Error'}")
    
    if 'error' not in results:
        exec_summary = results.get('execution_summary', {})
        print(f"Workflows executed: {exec_summary.get('total_workflows', 0)}")
        print(f"Success rate: {exec_summary.get('successful_workflows', 0)}/{exec_summary.get('total_workflows', 0)}")
        print(f"Overall confidence: {exec_summary.get('overall_confidence', 0):.2%}")
        
        # Save report
        report_path = orchestrator.save_research_report(results)
        print(f"Report saved to: {report_path}")
        
        # Display key insights
        final_analysis = results.get('final_analysis', {})
        key_insights = final_analysis.get('key_insights', [])
        
        if key_insights:
            print(f"\nKey Insights:")
            for i, insight in enumerate(key_insights[:5], 1):
                print(f"{i}. {insight}")
        
        # Display recommendations
        recommendations = final_analysis.get('recommendations', [])
        if recommendations:
            print(f"\nRecommendations:")
            for i, rec in enumerate(recommendations[:3], 1):
                print(f"{i}. {rec}")
    
    else:
        print(f"Error: {results['error']}")
    
    # Show learning summary
    learning_summary = orchestrator.get_agent_learning_summary()
    print(f"\nAgent Learning Summary:")
    print(f"Total analyses: {learning_summary.get('total_analyses', 0)}")
    print(f"Average quality: {learning_summary.get('average_quality_score', 0):.2f}")
    print(f"Learning trend: {learning_summary.get('learning_trend', 'unknown')}")

if __name__ == "__main__":
    main()
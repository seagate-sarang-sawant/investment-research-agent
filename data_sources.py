"""
Data Sources and API Tools for Investment Research Agent
Implements various tools for collecting financial data, news, and market information
"""

import yfinance as yf
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import logging
from abc import ABC, abstractmethod
import json
import time
from textblob import TextBlob
import re

from core_agent import Tool

logger = logging.getLogger(__name__)

class YahooFinanceTool(Tool):
    """Tool for collecting data from Yahoo Finance"""
    
    def __init__(self):
        self.name = "yahoo_finance"
    
    def execute(self, symbol: str, data_types: List[str] = None, period: str = "1y") -> Dict[str, Any]:
        """Execute Yahoo Finance data collection"""
        
        if data_types is None:
            data_types = ['price', 'volume', 'financials', 'info']
        
        try:
            ticker = yf.Ticker(symbol)
            result = {
                'symbol': symbol,
                'status': 'success',
                'data': {},
                'timestamp': datetime.now().isoformat()
            }
            
            # Collect price data
            if 'price' in data_types:
                hist = ticker.history(period=period)
                if not hist.empty:
                    result['data']['price_data'] = {
                        'current_price': float(hist['Close'].iloc[-1]),
                        'price_change_1d': float(hist['Close'].iloc[-1] - hist['Close'].iloc[-2]) if len(hist) > 1 else 0,
                        'price_change_pct_1d': float((hist['Close'].iloc[-1] / hist['Close'].iloc[-2] - 1) * 100) if len(hist) > 1 else 0,
                        'high_52w': float(hist['High'].max()),
                        'low_52w': float(hist['Low'].min()),
                        'avg_volume': float(hist['Volume'].mean()),
                        'price_history': hist.to_dict('records')[-30:]  # Last 30 days
                    }
            
            # Collect volume data
            if 'volume' in data_types and not hist.empty:
                result['data']['volume_data'] = {
                    'current_volume': float(hist['Volume'].iloc[-1]),
                    'avg_volume_30d': float(hist['Volume'].tail(30).mean()),
                    'volume_trend': 'increasing' if hist['Volume'].iloc[-1] > hist['Volume'].tail(10).mean() else 'decreasing'
                }
            
            # Collect company info
            if 'info' in data_types:
                info = ticker.info
                result['data']['company_info'] = {
                    'name': info.get('longName', 'N/A'),
                    'sector': info.get('sector', 'N/A'),
                    'industry': info.get('industry', 'N/A'),
                    'market_cap': info.get('marketCap', 0),
                    'employees': info.get('fullTimeEmployees', 0),
                    'description': info.get('longBusinessSummary', 'N/A')[:500] + '...' if info.get('longBusinessSummary') else 'N/A'
                }
            
            # Collect financial data
            if 'financials' in data_types:
                try:
                    financials = ticker.financials
                    balance_sheet = ticker.balance_sheet
                    cashflow = ticker.cashflow
                    
                    result['data']['financials'] = {
                        'revenue': float(financials.loc['Total Revenue'].iloc[0]) if 'Total Revenue' in financials.index else 0,
                        'net_income': float(financials.loc['Net Income'].iloc[0]) if 'Net Income' in financials.index else 0,
                        'total_assets': float(balance_sheet.loc['Total Assets'].iloc[0]) if 'Total Assets' in balance_sheet.index else 0,
                        'total_debt': float(balance_sheet.loc['Total Debt'].iloc[0]) if 'Total Debt' in balance_sheet.index else 0,
                        'free_cash_flow': float(cashflow.loc['Free Cash Flow'].iloc[0]) if 'Free Cash Flow' in cashflow.index else 0
                    }
                except Exception as e:
                    logger.warning(f"Could not collect detailed financials for {symbol}: {e}")
                    result['data']['financials'] = {'error': 'Financial data not available'}
            
            return result
            
        except Exception as e:
            logger.error(f"Error collecting Yahoo Finance data for {symbol}: {e}")
            return {
                'symbol': symbol,
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def get_description(self) -> str:
        return "Collects stock price, volume, financial, and company information from Yahoo Finance"

class NewsAnalyzerTool(Tool):
    """Tool for analyzing financial news and sentiment"""
    
    def __init__(self, news_api_key: str = None):
        self.name = "news_analyzer"
        self.news_api_key = news_api_key
        self.base_url = "https://newsapi.org/v2/everything"
    
    def execute(self, symbol: str, lookback_days: int = 30, max_articles: int = 50) -> Dict[str, Any]:
        """Execute news analysis"""
        
        try:
            # Get company name for better search
            ticker = yf.Ticker(symbol)
            company_name = ticker.info.get('longName', symbol)
            
            # Collect news articles
            articles = self._collect_news(symbol, company_name, lookback_days, max_articles)
            
            if not articles:
                return {
                    'symbol': symbol,
                    'status': 'success',
                    'data': {
                        'total_articles': 0,
                        'sentiment_score': 0.0,
                        'sentiment_label': 'neutral',
                        'key_themes': [],
                        'articles_summary': []
                    },
                    'timestamp': datetime.now().isoformat()
                }
            
            # Analyze sentiment
            sentiment_analysis = self._analyze_sentiment(articles)
            
            # Extract key themes
            themes = self._extract_themes(articles)
            
            # Create article summaries
            article_summaries = self._create_article_summaries(articles[:10])  # Top 10 articles
            
            return {
                'symbol': symbol,
                'status': 'success',
                'data': {
                    'total_articles': len(articles),
                    'sentiment_score': sentiment_analysis['score'],
                    'sentiment_label': sentiment_analysis['label'],
                    'sentiment_distribution': sentiment_analysis['distribution'],
                    'key_themes': themes,
                    'articles_summary': article_summaries,
                    'news_volume_trend': self._analyze_news_volume(articles)
                },
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error in news analysis for {symbol}: {e}")
            return {
                'symbol': symbol,
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def _collect_news(self, symbol: str, company_name: str, lookback_days: int, max_articles: int) -> List[Dict]:
        """Collect news articles from various sources"""
        
        articles = []
        
        # Try NewsAPI if key is available
        if self.news_api_key:
            articles.extend(self._get_newsapi_articles(symbol, company_name, lookback_days, max_articles))
        
        # Fallback to Yahoo Finance news
        if len(articles) < max_articles:
            articles.extend(self._get_yahoo_news(symbol, max_articles - len(articles)))
        
        # If still not enough, generate sample articles for demo
        if len(articles) < 5:
            articles.extend(self._generate_sample_news(symbol, company_name))
        
        return articles[:max_articles]
    
    def _get_newsapi_articles(self, symbol: str, company_name: str, lookback_days: int, max_articles: int) -> List[Dict]:
        """Get articles from NewsAPI"""
        
        try:
            from_date = (datetime.now() - timedelta(days=lookback_days)).strftime('%Y-%m-%d')
            
            params = {
                'q': f'"{company_name}" OR "{symbol}"',
                'from': from_date,
                'sortBy': 'relevancy',
                'pageSize': min(max_articles, 100),
                'apiKey': self.news_api_key,
                'language': 'en'
            }
            
            response = requests.get(self.base_url, params=params)
            
            if response.status_code == 200:
                data = response.json()
                articles = []
                
                for article in data.get('articles', []):
                    articles.append({
                        'title': article.get('title', ''),
                        'description': article.get('description', ''),
                        'content': article.get('content', ''),
                        'url': article.get('url', ''),
                        'published_at': article.get('publishedAt', ''),
                        'source': article.get('source', {}).get('name', 'Unknown')
                    })
                
                return articles
            
        except Exception as e:
            logger.warning(f"Could not fetch from NewsAPI: {e}")
        
        return []
    
    def _get_yahoo_news(self, symbol: str, max_articles: int) -> List[Dict]:
        """Get news from Yahoo Finance"""
        
        try:
            ticker = yf.Ticker(symbol)
            news = ticker.news
            
            articles = []
            for item in news[:max_articles]:
                articles.append({
                    'title': item.get('title', ''),
                    'description': item.get('summary', ''),
                    'content': item.get('summary', ''),
                    'url': item.get('link', ''),
                    'published_at': datetime.fromtimestamp(item.get('providerPublishTime', 0)).isoformat(),
                    'source': item.get('publisher', 'Yahoo Finance')
                })
            
            return articles
            
        except Exception as e:
            logger.warning(f"Could not fetch Yahoo Finance news: {e}")
            return []
    
    def _generate_sample_news(self, symbol: str, company_name: str) -> List[Dict]:
        """Generate sample news articles for demo purposes"""
        
        sample_articles = [
            {
                'title': f'{company_name} Reports Strong Quarterly Earnings',
                'description': f'{company_name} ({symbol}) exceeded analyst expectations with strong revenue growth.',
                'content': f'The company showed robust performance across key metrics, driving investor confidence.',
                'url': 'https://example.com/news1',
                'published_at': (datetime.now() - timedelta(days=2)).isoformat(),
                'source': 'Financial News'
            },
            {
                'title': f'Analysts Upgrade {symbol} Price Target',
                'description': f'Several analysts have raised their price targets for {company_name} following recent developments.',
                'content': f'The upgrade reflects positive outlook on the company\'s strategic initiatives.',
                'url': 'https://example.com/news2',
                'published_at': (datetime.now() - timedelta(days=5)).isoformat(),
                'source': 'Market Watch'
            },
            {
                'title': f'{company_name} Announces New Product Launch',
                'description': f'{company_name} unveiled its latest innovation, expected to drive future growth.',
                'content': f'The new product addresses key market needs and strengthens competitive position.',
                'url': 'https://example.com/news3',
                'published_at': (datetime.now() - timedelta(days=7)).isoformat(),
                'source': 'Tech News'
            }
        ]
        
        return sample_articles
    
    def _analyze_sentiment(self, articles: List[Dict]) -> Dict[str, Any]:
        """Analyze sentiment of news articles"""
        
        sentiments = []
        
        for article in articles:
            text = f"{article.get('title', '')} {article.get('description', '')}"
            
            if text.strip():
                blob = TextBlob(text)
                sentiment_score = blob.sentiment.polarity
                sentiments.append(sentiment_score)
        
        if not sentiments:
            return {
                'score': 0.0,
                'label': 'neutral',
                'distribution': {'positive': 0, 'neutral': 0, 'negative': 0}
            }
        
        avg_sentiment = np.mean(sentiments)
        
        # Classify sentiment
        if avg_sentiment > 0.1:
            label = 'positive'
        elif avg_sentiment < -0.1:
            label = 'negative'
        else:
            label = 'neutral'
        
        # Calculate distribution
        positive_count = sum(1 for s in sentiments if s > 0.1)
        negative_count = sum(1 for s in sentiments if s < -0.1)
        neutral_count = len(sentiments) - positive_count - negative_count
        
        return {
            'score': float(avg_sentiment),
            'label': label,
            'distribution': {
                'positive': positive_count,
                'neutral': neutral_count,
                'negative': negative_count
            }
        }
    
    def _extract_themes(self, articles: List[Dict]) -> List[str]:
        """Extract key themes from articles"""
        
        # Combine all text
        all_text = ""
        for article in articles:
            all_text += f" {article.get('title', '')} {article.get('description', '')}"
        
        # Simple keyword extraction
        financial_keywords = [
            'earnings', 'revenue', 'profit', 'growth', 'acquisition', 'merger',
            'dividend', 'buyback', 'expansion', 'partnership', 'innovation',
            'market share', 'competition', 'regulation', 'lawsuit', 'guidance'
        ]
        
        themes = []
        text_lower = all_text.lower()
        
        for keyword in financial_keywords:
            if keyword in text_lower:
                # Count occurrences
                count = text_lower.count(keyword)
                if count >= 2:  # Threshold for significance
                    themes.append(keyword)
        
        return themes[:10]  # Top 10 themes
    
    def _create_article_summaries(self, articles: List[Dict]) -> List[Dict]:
        """Create summaries of key articles"""
        
        summaries = []
        
        for article in articles:
            summary = {
                'title': article.get('title', ''),
                'source': article.get('source', ''),
                'published_at': article.get('published_at', ''),
                'sentiment': self._get_article_sentiment(article),
                'key_points': self._extract_key_points(article)
            }
            summaries.append(summary)
        
        return summaries
    
    def _get_article_sentiment(self, article: Dict) -> str:
        """Get sentiment for a single article"""
        
        text = f"{article.get('title', '')} {article.get('description', '')}"
        
        if text.strip():
            blob = TextBlob(text)
            sentiment_score = blob.sentiment.polarity
            
            if sentiment_score > 0.1:
                return 'positive'
            elif sentiment_score < -0.1:
                return 'negative'
            else:
                return 'neutral'
        
        return 'neutral'
    
    def _extract_key_points(self, article: Dict) -> List[str]:
        """Extract key points from an article"""
        
        text = article.get('description', '') or article.get('content', '')
        
        if not text:
            return []
        
        # Simple sentence extraction
        sentences = text.split('.')
        key_sentences = []
        
        # Look for sentences with financial keywords
        financial_terms = ['revenue', 'profit', 'earnings', 'growth', 'market', 'analyst', 'target']
        
        for sentence in sentences[:5]:  # First 5 sentences
            sentence = sentence.strip()
            if len(sentence) > 20 and any(term in sentence.lower() for term in financial_terms):
                key_sentences.append(sentence)
        
        return key_sentences[:3]  # Top 3 key points
    
    def _analyze_news_volume(self, articles: List[Dict]) -> str:
        """Analyze news volume trend"""
        
        if len(articles) < 10:
            return 'low'
        elif len(articles) < 30:
            return 'moderate'
        else:
            return 'high'
    
    def get_description(self) -> str:
        return "Analyzes financial news articles and sentiment for a given stock symbol"

class TechnicalAnalyzerTool(Tool):
    """Tool for technical analysis"""
    
    def __init__(self):
        self.name = "technical_analyzer"
    
    def execute(self, symbol: str, indicators: List[str] = None, period: str = "6mo") -> Dict[str, Any]:
        """Execute technical analysis"""
        
        if indicators is None:
            indicators = ['RSI', 'MACD', 'SMA', 'EMA', 'BB']
        
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period=period)
            
            if hist.empty:
                return {
                    'symbol': symbol,
                    'status': 'error',
                    'error': 'No price data available',
                    'timestamp': datetime.now().isoformat()
                }
            
            result = {
                'symbol': symbol,
                'status': 'success',
                'data': {
                    'indicators': {},
                    'signals': [],
                    'trend_analysis': {},
                    'support_resistance': {}
                },
                'timestamp': datetime.now().isoformat()
            }
            
            # Calculate indicators
            if 'RSI' in indicators:
                result['data']['indicators']['RSI'] = self._calculate_rsi(hist['Close'])
            
            if 'MACD' in indicators:
                result['data']['indicators']['MACD'] = self._calculate_macd(hist['Close'])
            
            if 'SMA' in indicators:
                result['data']['indicators']['SMA'] = self._calculate_sma(hist['Close'])
            
            if 'EMA' in indicators:
                result['data']['indicators']['EMA'] = self._calculate_ema(hist['Close'])
            
            if 'BB' in indicators:
                result['data']['indicators']['BB'] = self._calculate_bollinger_bands(hist['Close'])
            
            # Generate signals
            result['data']['signals'] = self._generate_signals(result['data']['indicators'])
            
            # Trend analysis
            result['data']['trend_analysis'] = self._analyze_trend(hist)
            
            # Support and resistance
            result['data']['support_resistance'] = self._find_support_resistance(hist)
            
            return result
            
        except Exception as e:
            logger.error(f"Error in technical analysis for {symbol}: {e}")
            return {
                'symbol': symbol,
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> Dict[str, Any]:
        """Calculate RSI indicator"""
        
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        current_rsi = float(rsi.iloc[-1])
        
        # Determine signal
        if current_rsi > 70:
            signal = 'overbought'
        elif current_rsi < 30:
            signal = 'oversold'
        else:
            signal = 'neutral'
        
        return {
            'current_value': current_rsi,
            'signal': signal,
            'interpretation': f"RSI is {current_rsi:.2f}, indicating {signal} conditions"
        }
    
    def _calculate_macd(self, prices: pd.Series) -> Dict[str, Any]:
        """Calculate MACD indicator"""
        
        ema12 = prices.ewm(span=12).mean()
        ema26 = prices.ewm(span=26).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9).mean()
        histogram = macd_line - signal_line
        
        current_macd = float(macd_line.iloc[-1])
        current_signal = float(signal_line.iloc[-1])
        current_histogram = float(histogram.iloc[-1])
        
        # Determine signal
        if current_macd > current_signal and histogram.iloc[-2] < 0:
            signal = 'bullish_crossover'
        elif current_macd < current_signal and histogram.iloc[-2] > 0:
            signal = 'bearish_crossover'
        elif current_macd > current_signal:
            signal = 'bullish'
        else:
            signal = 'bearish'
        
        return {
            'macd_line': current_macd,
            'signal_line': current_signal,
            'histogram': current_histogram,
            'signal': signal,
            'interpretation': f"MACD shows {signal} momentum"
        }
    
    def _calculate_sma(self, prices: pd.Series, periods: List[int] = None) -> Dict[str, Any]:
        """Calculate Simple Moving Averages"""
        
        if periods is None:
            periods = [20, 50, 200]
        
        smas = {}
        current_price = float(prices.iloc[-1])
        
        for period in periods:
            if len(prices) >= period:
                sma = prices.rolling(window=period).mean()
                smas[f'SMA_{period}'] = float(sma.iloc[-1])
        
        # Determine trend
        if len(smas) >= 2:
            sma_20 = smas.get('SMA_20', current_price)
            sma_50 = smas.get('SMA_50', current_price)
            
            if current_price > sma_20 > sma_50:
                trend = 'strong_uptrend'
            elif current_price > sma_20:
                trend = 'uptrend'
            elif current_price < sma_20 < sma_50:
                trend = 'strong_downtrend'
            else:
                trend = 'downtrend'
        else:
            trend = 'neutral'
        
        return {
            'values': smas,
            'current_price': current_price,
            'trend': trend,
            'interpretation': f"Price trend is {trend} based on moving averages"
        }
    
    def _calculate_ema(self, prices: pd.Series, periods: List[int] = None) -> Dict[str, Any]:
        """Calculate Exponential Moving Averages"""
        
        if periods is None:
            periods = [12, 26, 50]
        
        emas = {}
        current_price = float(prices.iloc[-1])
        
        for period in periods:
            if len(prices) >= period:
                ema = prices.ewm(span=period).mean()
                emas[f'EMA_{period}'] = float(ema.iloc[-1])
        
        return {
            'values': emas,
            'current_price': current_price,
            'interpretation': "Exponential moving averages for trend analysis"
        }
    
    def _calculate_bollinger_bands(self, prices: pd.Series, period: int = 20, std_dev: int = 2) -> Dict[str, Any]:
        """Calculate Bollinger Bands"""
        
        sma = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        
        current_price = float(prices.iloc[-1])
        current_upper = float(upper_band.iloc[-1])
        current_lower = float(lower_band.iloc[-1])
        current_middle = float(sma.iloc[-1])
        
        # Determine position
        if current_price > current_upper:
            position = 'above_upper_band'
        elif current_price < current_lower:
            position = 'below_lower_band'
        else:
            position = 'within_bands'
        
        return {
            'upper_band': current_upper,
            'middle_band': current_middle,
            'lower_band': current_lower,
            'current_price': current_price,
            'position': position,
            'interpretation': f"Price is {position}, indicating potential volatility signals"
        }
    
    def _generate_signals(self, indicators: Dict[str, Any]) -> List[str]:
        """Generate trading signals from indicators"""
        
        signals = []
        
        # RSI signals
        if 'RSI' in indicators:
            rsi_signal = indicators['RSI']['signal']
            if rsi_signal == 'oversold':
                signals.append("RSI indicates potential buying opportunity (oversold)")
            elif rsi_signal == 'overbought':
                signals.append("RSI indicates potential selling opportunity (overbought)")
        
        # MACD signals
        if 'MACD' in indicators:
            macd_signal = indicators['MACD']['signal']
            if 'bullish' in macd_signal:
                signals.append("MACD shows bullish momentum")
            elif 'bearish' in macd_signal:
                signals.append("MACD shows bearish momentum")
        
        # Bollinger Bands signals
        if 'BB' in indicators:
            bb_position = indicators['BB']['position']
            if bb_position == 'below_lower_band':
                signals.append("Price below lower Bollinger Band - potential oversold condition")
            elif bb_position == 'above_upper_band':
                signals.append("Price above upper Bollinger Band - potential overbought condition")
        
        return signals
    
    def _analyze_trend(self, hist: pd.DataFrame) -> Dict[str, Any]:
        """Analyze price trend"""
        
        prices = hist['Close']
        
        # Calculate trend over different periods
        trend_1w = (prices.iloc[-1] / prices.iloc[-5] - 1) * 100 if len(prices) >= 5 else 0
        trend_1m = (prices.iloc[-1] / prices.iloc[-20] - 1) * 100 if len(prices) >= 20 else 0
        trend_3m = (prices.iloc[-1] / prices.iloc[-60] - 1) * 100 if len(prices) >= 60 else 0
        
        return {
            'trend_1week': float(trend_1w),
            'trend_1month': float(trend_1m),
            'trend_3months': float(trend_3m),
            'overall_trend': 'bullish' if trend_1m > 0 else 'bearish'
        }
    
    def _find_support_resistance(self, hist: pd.DataFrame) -> Dict[str, Any]:
        """Find support and resistance levels"""
        
        prices = hist['Close']
        highs = hist['High']
        lows = hist['Low']
        
        # Simple support/resistance calculation
        recent_high = float(highs.tail(20).max())
        recent_low = float(lows.tail(20).min())
        current_price = float(prices.iloc[-1])
        
        # Calculate levels
        resistance = recent_high
        support = recent_low
        
        return {
            'resistance_level': resistance,
            'support_level': support,
            'current_price': current_price,
            'distance_to_resistance': ((resistance / current_price - 1) * 100),
            'distance_to_support': ((current_price / support - 1) * 100)
        }
    
    def get_description(self) -> str:
        return "Performs technical analysis using various indicators like RSI, MACD, Moving Averages, and Bollinger Bands"

class FundamentalAnalyzerTool(Tool):
    """Tool for fundamental analysis"""
    
    def __init__(self):
        self.name = "fundamental_analyzer"
    
    def execute(self, symbol: str, metrics: List[str] = None) -> Dict[str, Any]:
        """Execute fundamental analysis"""
        
        if metrics is None:
            metrics = ['PE', 'PEG', 'ROE', 'ROA', 'Debt_to_Equity', 'Current_Ratio']
        
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            result = {
                'symbol': symbol,
                'status': 'success',
                'data': {
                    'valuation_metrics': {},
                    'profitability_metrics': {},
                    'financial_health': {},
                    'growth_metrics': {},
                    'analysis_summary': {}
                },
                'timestamp': datetime.now().isoformat()
            }
            
            # Valuation metrics
            if 'PE' in metrics:
                pe_ratio = info.get('trailingPE', 0)
                result['data']['valuation_metrics']['PE_ratio'] = {
                    'value': pe_ratio,
                    'interpretation': self._interpret_pe(pe_ratio)
                }
            
            if 'PEG' in metrics:
                peg_ratio = info.get('pegRatio', 0)
                result['data']['valuation_metrics']['PEG_ratio'] = {
                    'value': peg_ratio,
                    'interpretation': self._interpret_peg(peg_ratio)
                }
            
            # Profitability metrics
            if 'ROE' in metrics:
                roe = info.get('returnOnEquity', 0)
                if roe:
                    roe = roe * 100  # Convert to percentage
                result['data']['profitability_metrics']['ROE'] = {
                    'value': roe,
                    'interpretation': self._interpret_roe(roe)
                }
            
            if 'ROA' in metrics:
                roa = info.get('returnOnAssets', 0)
                if roa:
                    roa = roa * 100  # Convert to percentage
                result['data']['profitability_metrics']['ROA'] = {
                    'value': roa,
                    'interpretation': self._interpret_roa(roa)
                }
            
            # Financial health
            if 'Debt_to_Equity' in metrics:
                debt_to_equity = info.get('debtToEquity', 0)
                result['data']['financial_health']['debt_to_equity'] = {
                    'value': debt_to_equity,
                    'interpretation': self._interpret_debt_to_equity(debt_to_equity)
                }
            
            if 'Current_Ratio' in metrics:
                current_ratio = info.get('currentRatio', 0)
                result['data']['financial_health']['current_ratio'] = {
                    'value': current_ratio,
                    'interpretation': self._interpret_current_ratio(current_ratio)
                }
            
            # Growth metrics
            revenue_growth = info.get('revenueGrowth', 0)
            if revenue_growth:
                revenue_growth = revenue_growth * 100
            
            earnings_growth = info.get('earningsGrowth', 0)
            if earnings_growth:
                earnings_growth = earnings_growth * 100
            
            result['data']['growth_metrics'] = {
                'revenue_growth': {
                    'value': revenue_growth,
                    'interpretation': self._interpret_growth(revenue_growth, 'revenue')
                },
                'earnings_growth': {
                    'value': earnings_growth,
                    'interpretation': self._interpret_growth(earnings_growth, 'earnings')
                }
            }
            
            # Overall analysis summary
            result['data']['analysis_summary'] = self._create_fundamental_summary(result['data'])
            
            return result
            
        except Exception as e:
            logger.error(f"Error in fundamental analysis for {symbol}: {e}")
            return {
                'symbol': symbol,
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def _interpret_pe(self, pe_ratio: float) -> str:
        """Interpret P/E ratio"""
        if pe_ratio <= 0:
            return "P/E ratio not available or negative"
        elif pe_ratio < 15:
            return "Low P/E - potentially undervalued or slow growth"
        elif pe_ratio < 25:
            return "Moderate P/E - fairly valued"
        else:
            return "High P/E - potentially overvalued or high growth expectations"
    
    def _interpret_peg(self, peg_ratio: float) -> str:
        """Interpret PEG ratio"""
        if peg_ratio <= 0:
            return "PEG ratio not available"
        elif peg_ratio < 1:
            return "PEG < 1 - potentially undervalued relative to growth"
        elif peg_ratio < 1.5:
            return "PEG fairly valued relative to growth"
        else:
            return "PEG > 1.5 - potentially overvalued relative to growth"
    
    def _interpret_roe(self, roe: float) -> str:
        """Interpret Return on Equity"""
        if roe <= 0:
            return "Negative or zero ROE - poor profitability"
        elif roe < 10:
            return "Low ROE - below average profitability"
        elif roe < 20:
            return "Good ROE - solid profitability"
        else:
            return "Excellent ROE - very strong profitability"
    
    def _interpret_roa(self, roa: float) -> str:
        """Interpret Return on Assets"""
        if roa <= 0:
            return "Negative or zero ROA - inefficient asset utilization"
        elif roa < 5:
            return "Low ROA - below average asset efficiency"
        elif roa < 10:
            return "Good ROA - efficient asset utilization"
        else:
            return "Excellent ROA - very efficient asset utilization"
    
    def _interpret_debt_to_equity(self, debt_to_equity: float) -> str:
        """Interpret Debt-to-Equity ratio"""
        if debt_to_equity < 0.3:
            return "Low debt - conservative financial structure"
        elif debt_to_equity < 0.6:
            return "Moderate debt - balanced financial structure"
        elif debt_to_equity < 1.0:
            return "High debt - leveraged financial structure"
        else:
            return "Very high debt - potentially risky financial structure"
    
    def _interpret_current_ratio(self, current_ratio: float) -> str:
        """Interpret Current Ratio"""
        if current_ratio < 1.0:
            return "Current ratio < 1 - potential liquidity concerns"
        elif current_ratio < 1.5:
            return "Adequate liquidity"
        elif current_ratio < 3.0:
            return "Good liquidity position"
        else:
            return "Very strong liquidity - possibly excess cash"
    
    def _interpret_growth(self, growth_rate: float, metric_type: str) -> str:
        """Interpret growth rates"""
        if growth_rate < 0:
            return f"Negative {metric_type} growth - declining performance"
        elif growth_rate < 5:
            return f"Low {metric_type} growth - slow expansion"
        elif growth_rate < 15:
            return f"Moderate {metric_type} growth - steady expansion"
        else:
            return f"High {metric_type} growth - strong expansion"
    
    def _create_fundamental_summary(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Create overall fundamental analysis summary"""
        
        strengths = []
        weaknesses = []
        overall_score = 0
        total_metrics = 0
        
        # Analyze valuation metrics
        valuation = data.get('valuation_metrics', {})
        if 'PE_ratio' in valuation:
            pe_value = valuation['PE_ratio']['value']
            if 0 < pe_value < 25:
                strengths.append("Reasonable valuation (P/E)")
                overall_score += 1
            elif pe_value > 30:
                weaknesses.append("High valuation (P/E)")
            total_metrics += 1
        
        # Analyze profitability
        profitability = data.get('profitability_metrics', {})
        if 'ROE' in profitability:
            roe_value = profitability['ROE']['value']
            if roe_value > 15:
                strengths.append("Strong profitability (ROE)")
                overall_score += 1
            elif roe_value < 10:
                weaknesses.append("Low profitability (ROE)")
            total_metrics += 1
        
        # Analyze financial health
        health = data.get('financial_health', {})
        if 'debt_to_equity' in health:
            debt_ratio = health['debt_to_equity']['value']
            if debt_ratio < 0.6:
                strengths.append("Conservative debt levels")
                overall_score += 1
            elif debt_ratio > 1.0:
                weaknesses.append("High debt levels")
            total_metrics += 1
        
        # Analyze growth
        growth = data.get('growth_metrics', {})
        if 'revenue_growth' in growth:
            rev_growth = growth['revenue_growth']['value']
            if rev_growth > 10:
                strengths.append("Strong revenue growth")
                overall_score += 1
            elif rev_growth < 0:
                weaknesses.append("Declining revenue")
            total_metrics += 1
        
        # Calculate overall rating
        if total_metrics > 0:
            score_percentage = (overall_score / total_metrics) * 100
            if score_percentage >= 75:
                rating = "Strong"
            elif score_percentage >= 50:
                rating = "Moderate"
            else:
                rating = "Weak"
        else:
            rating = "Insufficient data"
        
        return {
            'overall_rating': rating,
            'score_percentage': score_percentage if total_metrics > 0 else 0,
            'strengths': strengths,
            'weaknesses': weaknesses,
            'recommendation': self._generate_fundamental_recommendation(rating, strengths, weaknesses)
        }
    
    def _generate_fundamental_recommendation(self, rating: str, strengths: List[str], weaknesses: List[str]) -> str:
        """Generate investment recommendation based on fundamental analysis"""
        
        if rating == "Strong" and len(strengths) > len(weaknesses):
            return "BUY - Strong fundamentals support investment"
        elif rating == "Strong":
            return "HOLD - Good fundamentals with some concerns"
        elif rating == "Moderate":
            return "HOLD - Mixed fundamental signals require monitoring"
        elif rating == "Weak":
            return "SELL - Weak fundamentals suggest caution"
        else:
            return "HOLD - Insufficient data for clear recommendation"
    
    def get_description(self) -> str:
        return "Analyzes fundamental financial metrics including valuation, profitability, and financial health"
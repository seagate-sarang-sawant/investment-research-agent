"""
Workflow Patterns for Investment Research Agent
Implements Prompt Chaining, Routing, and Evaluator-Optimizer patterns
"""

import json
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass
import re
from textblob import TextBlob

from core_agent import Tool

logger = logging.getLogger(__name__)

@dataclass
class ChainStep:
    """Represents a step in a prompt chain"""
    name: str
    input_data: Dict[str, Any]
    output_data: Dict[str, Any]
    processing_time: float
    status: str
    error_message: Optional[str] = None

class PromptChainProcessor:
    """Implements Prompt Chaining workflow: News → Preprocess → Classify → Extract → Summarize"""
    
    def __init__(self):
        self.chain_steps = []
        self.current_context = {}
    
    def execute_chain(self, symbol: str, raw_news_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Execute the complete prompt chaining workflow"""
        
        logger.info(f"Starting prompt chain for {symbol}")
        self.chain_steps = []
        self.current_context = {'symbol': symbol}
        
        try:
            # Step 1: Ingest News
            step1_result = self._step1_ingest_news(raw_news_data)
            
            # Step 2: Preprocess
            step2_result = self._step2_preprocess(step1_result)
            
            # Step 3: Classify
            step3_result = self._step3_classify(step2_result)
            
            # Step 4: Extract
            step4_result = self._step4_extract(step3_result)
            
            # Step 5: Summarize
            step5_result = self._step5_summarize(step4_result)
            
            return {
                'symbol': symbol,
                'status': 'success',
                'final_result': step5_result,
                'chain_steps': [step.__dict__ for step in self.chain_steps],
                'processing_summary': self._create_processing_summary(),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error in prompt chain execution: {e}")
            return {
                'symbol': symbol,
                'status': 'error',
                'error': str(e),
                'chain_steps': [step.__dict__ for step in self.chain_steps],
                'timestamp': datetime.now().isoformat()
            }
    
    def _step1_ingest_news(self, raw_news_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Step 1: Ingest and validate news data"""
        
        start_time = datetime.now()
        
        try:
            # Validate and structure news data
            processed_articles = []
            
            for article in raw_news_data:
                if self._validate_article(article):
                    processed_article = {
                        'id': len(processed_articles),
                        'title': article.get('title', '').strip(),
                        'content': article.get('description', '') or article.get('content', ''),
                        'source': article.get('source', 'Unknown'),
                        'published_at': article.get('published_at', ''),
                        'url': article.get('url', ''),
                        'raw_data': article
                    }
                    processed_articles.append(processed_article)
            
            result = {
                'total_articles': len(processed_articles),
                'valid_articles': len(processed_articles),
                'articles': processed_articles,
                'ingestion_stats': {
                    'sources': list(set(article['source'] for article in processed_articles)),
                    'date_range': self._get_date_range(processed_articles),
                    'avg_content_length': sum(len(article['content']) for article in processed_articles) / len(processed_articles) if processed_articles else 0
                }
            }
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            step = ChainStep(
                name="ingest_news",
                input_data={'raw_articles_count': len(raw_news_data)},
                output_data=result,
                processing_time=processing_time,
                status="success"
            )
            
            self.chain_steps.append(step)
            self.current_context['ingested_articles'] = processed_articles
            
            logger.info(f"Step 1 completed: Ingested {len(processed_articles)} articles")
            return result
            
        except Exception as e:
            processing_time = (datetime.now() - start_time).total_seconds()
            step = ChainStep(
                name="ingest_news",
                input_data={'raw_articles_count': len(raw_news_data)},
                output_data={},
                processing_time=processing_time,
                status="error",
                error_message=str(e)
            )
            self.chain_steps.append(step)
            raise e
    
    def _step2_preprocess(self, ingestion_result: Dict[str, Any]) -> Dict[str, Any]:
        """Step 2: Preprocess text data"""
        
        start_time = datetime.now()
        
        try:
            articles = ingestion_result['articles']
            preprocessed_articles = []
            
            for article in articles:
                # Clean and preprocess text
                cleaned_title = self._clean_text(article['title'])
                cleaned_content = self._clean_text(article['content'])
                
                # Extract keywords
                keywords = self._extract_keywords(cleaned_title + ' ' + cleaned_content)
                
                # Calculate readability metrics
                readability = self._calculate_readability(cleaned_content)
                
                preprocessed_article = {
                    **article,
                    'cleaned_title': cleaned_title,
                    'cleaned_content': cleaned_content,
                    'keywords': keywords,
                    'readability_score': readability,
                    'word_count': len(cleaned_content.split()),
                    'sentence_count': len(cleaned_content.split('.'))
                }
                
                preprocessed_articles.append(preprocessed_article)
            
            result = {
                'preprocessed_articles': preprocessed_articles,
                'preprocessing_stats': {
                    'total_words': sum(article['word_count'] for article in preprocessed_articles),
                    'avg_readability': sum(article['readability_score'] for article in preprocessed_articles) / len(preprocessed_articles),
                    'common_keywords': self._get_common_keywords(preprocessed_articles)
                }
            }
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            step = ChainStep(
                name="preprocess",
                input_data={'articles_count': len(articles)},
                output_data=result,
                processing_time=processing_time,
                status="success"
            )
            
            self.chain_steps.append(step)
            self.current_context['preprocessed_articles'] = preprocessed_articles
            
            logger.info(f"Step 2 completed: Preprocessed {len(preprocessed_articles)} articles")
            return result
            
        except Exception as e:
            processing_time = (datetime.now() - start_time).total_seconds()
            step = ChainStep(
                name="preprocess",
                input_data={'articles_count': len(ingestion_result.get('articles', []))},
                output_data={},
                processing_time=processing_time,
                status="error",
                error_message=str(e)
            )
            self.chain_steps.append(step)
            raise e
    
    def _step3_classify(self, preprocessing_result: Dict[str, Any]) -> Dict[str, Any]:
        """Step 3: Classify articles by type and sentiment"""
        
        start_time = datetime.now()
        
        try:
            articles = preprocessing_result['preprocessed_articles']
            classified_articles = []
            
            for article in articles:
                # Classify article type
                article_type = self._classify_article_type(article['cleaned_content'])
                
                # Analyze sentiment
                sentiment = self._analyze_sentiment(article['cleaned_title'] + ' ' + article['cleaned_content'])
                
                # Determine relevance to financial analysis
                relevance_score = self._calculate_relevance_score(article['cleaned_content'])
                
                # Classify urgency
                urgency = self._classify_urgency(article['cleaned_content'])
                
                classified_article = {
                    **article,
                    'article_type': article_type,
                    'sentiment': sentiment,
                    'relevance_score': relevance_score,
                    'urgency': urgency,
                    'classification_confidence': self._calculate_classification_confidence(article_type, sentiment, relevance_score)
                }
                
                classified_articles.append(classified_article)
            
            # Create classification summary
            classification_summary = self._create_classification_summary(classified_articles)
            
            result = {
                'classified_articles': classified_articles,
                'classification_summary': classification_summary
            }
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            step = ChainStep(
                name="classify",
                input_data={'articles_count': len(articles)},
                output_data=result,
                processing_time=processing_time,
                status="success"
            )
            
            self.chain_steps.append(step)
            self.current_context['classified_articles'] = classified_articles
            
            logger.info(f"Step 3 completed: Classified {len(classified_articles)} articles")
            return result
            
        except Exception as e:
            processing_time = (datetime.now() - start_time).total_seconds()
            step = ChainStep(
                name="classify",
                input_data={'articles_count': len(preprocessing_result.get('preprocessed_articles', []))},
                output_data={},
                processing_time=processing_time,
                status="error",
                error_message=str(e)
            )
            self.chain_steps.append(step)
            raise e
    
    def _step4_extract(self, classification_result: Dict[str, Any]) -> Dict[str, Any]:
        """Step 4: Extract key information and insights"""
        
        start_time = datetime.now()
        
        try:
            articles = classification_result['classified_articles']
            
            # Extract key entities (companies, people, financial metrics)
            entities = self._extract_entities(articles)
            
            # Extract financial metrics mentioned
            financial_metrics = self._extract_financial_metrics(articles)
            
            # Extract key events and announcements
            events = self._extract_events(articles)
            
            # Extract analyst opinions and price targets
            analyst_opinions = self._extract_analyst_opinions(articles)
            
            # Extract risk factors
            risk_factors = self._extract_risk_factors(articles)
            
            # Extract opportunities
            opportunities = self._extract_opportunities(articles)
            
            result = {
                'extracted_entities': entities,
                'financial_metrics': financial_metrics,
                'key_events': events,
                'analyst_opinions': analyst_opinions,
                'risk_factors': risk_factors,
                'opportunities': opportunities,
                'extraction_stats': {
                    'total_entities': len(entities),
                    'total_metrics': len(financial_metrics),
                    'total_events': len(events),
                    'high_relevance_articles': len([a for a in articles if a['relevance_score'] > 0.7])
                }
            }
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            step = ChainStep(
                name="extract",
                input_data={'articles_count': len(articles)},
                output_data=result,
                processing_time=processing_time,
                status="success"
            )
            
            self.chain_steps.append(step)
            self.current_context['extracted_data'] = result
            
            logger.info(f"Step 4 completed: Extracted insights from {len(articles)} articles")
            return result
            
        except Exception as e:
            processing_time = (datetime.now() - start_time).total_seconds()
            step = ChainStep(
                name="extract",
                input_data={'articles_count': len(classification_result.get('classified_articles', []))},
                output_data={},
                processing_time=processing_time,
                status="error",
                error_message=str(e)
            )
            self.chain_steps.append(step)
            raise e
    
    def _step5_summarize(self, extraction_result: Dict[str, Any]) -> Dict[str, Any]:
        """Step 5: Summarize findings and create actionable insights"""
        
        start_time = datetime.now()
        
        try:
            # Create executive summary
            executive_summary = self._create_executive_summary(extraction_result)
            
            # Generate key insights
            key_insights = self._generate_key_insights(extraction_result)
            
            # Create sentiment overview
            sentiment_overview = self._create_sentiment_overview()
            
            # Generate recommendations
            recommendations = self._generate_recommendations(extraction_result)
            
            # Create risk assessment
            risk_assessment = self._create_risk_assessment(extraction_result)
            
            # Generate market outlook
            market_outlook = self._generate_market_outlook(extraction_result)
            
            result = {
                'executive_summary': executive_summary,
                'key_insights': key_insights,
                'sentiment_overview': sentiment_overview,
                'recommendations': recommendations,
                'risk_assessment': risk_assessment,
                'market_outlook': market_outlook,
                'confidence_score': self._calculate_overall_confidence(),
                'data_quality_score': self._assess_data_quality()
            }
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            step = ChainStep(
                name="summarize",
                input_data={'extraction_data_size': len(str(extraction_result))},
                output_data=result,
                processing_time=processing_time,
                status="success"
            )
            
            self.chain_steps.append(step)
            
            logger.info("Step 5 completed: Generated final summary and insights")
            return result
            
        except Exception as e:
            processing_time = (datetime.now() - start_time).total_seconds()
            step = ChainStep(
                name="summarize",
                input_data={'extraction_data_size': len(str(extraction_result))},
                output_data={},
                processing_time=processing_time,
                status="error",
                error_message=str(e)
            )
            self.chain_steps.append(step)
            raise e
    
    # Helper methods for each step
    
    def _validate_article(self, article: Dict[str, Any]) -> bool:
        """Validate if article has minimum required fields"""
        required_fields = ['title']
        return all(field in article and article[field] for field in required_fields)
    
    def _get_date_range(self, articles: List[Dict[str, Any]]) -> Dict[str, str]:
        """Get date range of articles"""
        dates = [article.get('published_at', '') for article in articles if article.get('published_at')]
        if dates:
            return {'earliest': min(dates), 'latest': max(dates)}
        return {'earliest': '', 'latest': ''}
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:]', '', text)
        
        return text.strip()
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text"""
        if not text:
            return []
        
        # Simple keyword extraction
        financial_keywords = [
            'earnings', 'revenue', 'profit', 'loss', 'growth', 'decline',
            'acquisition', 'merger', 'dividend', 'buyback', 'guidance',
            'forecast', 'outlook', 'target', 'upgrade', 'downgrade'
        ]
        
        text_lower = text.lower()
        found_keywords = []
        
        for keyword in financial_keywords:
            if keyword in text_lower:
                found_keywords.append(keyword)
        
        return found_keywords
    
    def _calculate_readability(self, text: str) -> float:
        """Calculate readability score (simplified)"""
        if not text:
            return 0.0
        
        words = text.split()
        sentences = text.split('.')
        
        if len(sentences) == 0:
            return 0.0
        
        avg_words_per_sentence = len(words) / len(sentences)
        
        # Simple readability score (lower is more readable)
        readability = min(10.0, avg_words_per_sentence / 2)
        return readability
    
    def _get_common_keywords(self, articles: List[Dict[str, Any]]) -> List[str]:
        """Get most common keywords across articles"""
        from collections import Counter
        
        all_keywords = []
        for article in articles:
            all_keywords.extend(article.get('keywords', []))
        
        counter = Counter(all_keywords)
        return [keyword for keyword, count in counter.most_common(10)]
    
    def _classify_article_type(self, content: str) -> str:
        """Classify article type based on content"""
        content_lower = content.lower()
        
        if any(word in content_lower for word in ['earnings', 'quarterly', 'annual report']):
            return 'earnings'
        elif any(word in content_lower for word in ['acquisition', 'merger', 'deal']):
            return 'corporate_action'
        elif any(word in content_lower for word in ['analyst', 'upgrade', 'downgrade', 'target']):
            return 'analyst_opinion'
        elif any(word in content_lower for word in ['product', 'launch', 'innovation']):
            return 'product_news'
        elif any(word in content_lower for word in ['regulation', 'legal', 'lawsuit']):
            return 'regulatory'
        else:
            return 'general'
    
    def _analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment of text"""
        if not text:
            return {'polarity': 0.0, 'subjectivity': 0.0, 'label': 'neutral'}
        
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        if polarity > 0.1:
            label = 'positive'
        elif polarity < -0.1:
            label = 'negative'
        else:
            label = 'neutral'
        
        return {
            'polarity': polarity,
            'subjectivity': subjectivity,
            'label': label
        }
    
    def _calculate_relevance_score(self, content: str) -> float:
        """Calculate relevance score for financial analysis"""
        if not content:
            return 0.0
        
        financial_terms = [
            'revenue', 'earnings', 'profit', 'loss', 'growth', 'market share',
            'competition', 'valuation', 'pe ratio', 'dividend', 'cash flow',
            'debt', 'equity', 'roi', 'margin', 'forecast', 'guidance'
        ]
        
        content_lower = content.lower()
        matches = sum(1 for term in financial_terms if term in content_lower)
        
        # Normalize to 0-1 scale
        relevance_score = min(1.0, matches / 5)
        return relevance_score
    
    def _classify_urgency(self, content: str) -> str:
        """Classify urgency of news"""
        content_lower = content.lower()
        
        urgent_keywords = ['breaking', 'urgent', 'immediate', 'emergency', 'crisis']
        high_keywords = ['earnings', 'acquisition', 'merger', 'lawsuit', 'investigation']
        
        if any(word in content_lower for word in urgent_keywords):
            return 'urgent'
        elif any(word in content_lower for word in high_keywords):
            return 'high'
        else:
            return 'normal'
    
    def _calculate_classification_confidence(self, article_type: str, sentiment: Dict[str, Any], relevance_score: float) -> float:
        """Calculate confidence in classification"""
        confidence = 0.5  # Base confidence
        
        # Increase confidence based on clear article type
        if article_type != 'general':
            confidence += 0.2
        
        # Increase confidence based on strong sentiment
        if abs(sentiment['polarity']) > 0.3:
            confidence += 0.2
        
        # Increase confidence based on relevance
        confidence += relevance_score * 0.3
        
        return min(1.0, confidence)
    
    def _create_classification_summary(self, articles: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create summary of classification results"""
        from collections import Counter
        
        types = [article['article_type'] for article in articles]
        sentiments = [article['sentiment']['label'] for article in articles]
        urgencies = [article['urgency'] for article in articles]
        
        return {
            'article_types': dict(Counter(types)),
            'sentiment_distribution': dict(Counter(sentiments)),
            'urgency_distribution': dict(Counter(urgencies)),
            'avg_relevance_score': sum(article['relevance_score'] for article in articles) / len(articles),
            'high_relevance_count': len([a for a in articles if a['relevance_score'] > 0.7])
        }
    
    def _extract_entities(self, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract named entities from articles"""
        entities = []
        
        # Simple entity extraction (in a real implementation, you'd use NER)
        for article in articles:
            content = article['cleaned_content']
            
            # Extract company names (simplified)
            company_patterns = [
                r'\b[A-Z][a-z]+ (?:Inc|Corp|Ltd|LLC|Co)\b',
                r'\b[A-Z]{2,5}\b'  # Stock symbols
            ]
            
            for pattern in company_patterns:
                matches = re.findall(pattern, content)
                for match in matches:
                    entities.append({
                        'text': match,
                        'type': 'company',
                        'article_id': article['id'],
                        'confidence': 0.8
                    })
        
        return entities[:20]  # Limit to top 20
    
    def _extract_financial_metrics(self, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract financial metrics mentioned in articles"""
        metrics = []
        
        metric_patterns = {
            'revenue': r'revenue of \$?([\d,\.]+)\s*(million|billion)?',
            'earnings': r'earnings of \$?([\d,\.]+)\s*(million|billion)?',
            'price_target': r'price target of \$?([\d,\.]+)',
            'pe_ratio': r'p/e ratio of ([\d,\.]+)',
        }
        
        for article in articles:
            content = article['cleaned_content'].lower()
            
            for metric_name, pattern in metric_patterns.items():
                matches = re.findall(pattern, content)
                for match in matches:
                    value = match[0] if isinstance(match, tuple) else match
                    unit = match[1] if isinstance(match, tuple) and len(match) > 1 else ''
                    
                    metrics.append({
                        'metric': metric_name,
                        'value': value,
                        'unit': unit,
                        'article_id': article['id'],
                        'confidence': 0.7
                    })
        
        return metrics
    
    def _extract_events(self, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract key events from articles"""
        events = []
        
        event_keywords = {
            'earnings_release': ['earnings release', 'quarterly results', 'annual results'],
            'acquisition': ['acquisition', 'acquires', 'bought'],
            'merger': ['merger', 'merge with', 'combining with'],
            'product_launch': ['launches', 'introduces', 'unveils'],
            'partnership': ['partnership', 'partners with', 'collaboration']
        }
        
        for article in articles:
            content = article['cleaned_content'].lower()
            
            for event_type, keywords in event_keywords.items():
                if any(keyword in content for keyword in keywords):
                    events.append({
                        'event_type': event_type,
                        'description': article['title'],
                        'article_id': article['id'],
                        'urgency': article['urgency'],
                        'sentiment': article['sentiment']['label']
                    })
        
        return events
    
    def _extract_analyst_opinions(self, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract analyst opinions and recommendations"""
        opinions = []
        
        opinion_patterns = {
            'upgrade': r'upgrade[sd]?\s+to\s+(\w+)',
            'downgrade': r'downgrade[sd]?\s+to\s+(\w+)',
            'rating': r'rating of (\w+)',
            'recommendation': r'recommend[s]?\s+(\w+)'
        }
        
        for article in articles:
            if article['article_type'] == 'analyst_opinion':
                content = article['cleaned_content'].lower()
                
                for opinion_type, pattern in opinion_patterns.items():
                    matches = re.findall(pattern, content)
                    for match in matches:
                        opinions.append({
                            'opinion_type': opinion_type,
                            'value': match,
                            'article_id': article['id'],
                            'source': article['source']
                        })
        
        return opinions
    
    def _extract_risk_factors(self, articles: List[Dict[str, Any]]) -> List[str]:
        """Extract risk factors mentioned in articles"""
        risk_keywords = [
            'risk', 'concern', 'challenge', 'threat', 'uncertainty',
            'volatility', 'decline', 'loss', 'lawsuit', 'investigation'
        ]
        
        risks = []
        for article in articles:
            content = article['cleaned_content'].lower()
            
            for keyword in risk_keywords:
                if keyword in content:
                    # Extract sentence containing the risk keyword
                    sentences = content.split('.')
                    for sentence in sentences:
                        if keyword in sentence and len(sentence.strip()) > 20:
                            risks.append(sentence.strip())
                            break
        
        return list(set(risks))[:10]  # Remove duplicates and limit
    
    def _extract_opportunities(self, articles: List[Dict[str, Any]]) -> List[str]:
        """Extract opportunities mentioned in articles"""
        opportunity_keywords = [
            'opportunity', 'growth', 'expansion', 'innovation', 'partnership',
            'market share', 'competitive advantage', 'breakthrough'
        ]
        
        opportunities = []
        for article in articles:
            content = article['cleaned_content'].lower()
            
            for keyword in opportunity_keywords:
                if keyword in content:
                    # Extract sentence containing the opportunity keyword
                    sentences = content.split('.')
                    for sentence in sentences:
                        if keyword in sentence and len(sentence.strip()) > 20:
                            opportunities.append(sentence.strip())
                            break
        
        return list(set(opportunities))[:10]  # Remove duplicates and limit
    
    def _create_executive_summary(self, extraction_result: Dict[str, Any]) -> str:
        """Create executive summary of findings"""
        
        events = extraction_result.get('key_events', [])
        metrics = extraction_result.get('financial_metrics', [])
        opinions = extraction_result.get('analyst_opinions', [])
        
        summary_parts = []
        
        # Key events summary
        if events:
            event_types = list(set(event['event_type'] for event in events))
            summary_parts.append(f"Key developments include {', '.join(event_types)}")
        
        # Financial metrics summary
        if metrics:
            summary_parts.append(f"Financial metrics mentioned include {len(metrics)} data points")
        
        # Analyst opinions summary
        if opinions:
            summary_parts.append(f"Analyst activity includes {len(opinions)} opinion updates")
        
        if summary_parts:
            return ". ".join(summary_parts) + "."
        else:
            return "Limited significant developments identified in recent news coverage."
    
    def _generate_key_insights(self, extraction_result: Dict[str, Any]) -> List[str]:
        """Generate key insights from extracted data"""
        insights = []
        
        # Analyze events
        events = extraction_result.get('key_events', [])
        if events:
            event_types = [event['event_type'] for event in events]
            from collections import Counter
            most_common_event = Counter(event_types).most_common(1)
            if most_common_event:
                insights.append(f"Primary focus on {most_common_event[0][0]} activities")
        
        # Analyze sentiment patterns
        if hasattr(self, 'current_context') and 'classified_articles' in self.current_context:
            articles = self.current_context['classified_articles']
            positive_articles = [a for a in articles if a['sentiment']['label'] == 'positive']
            negative_articles = [a for a in articles if a['sentiment']['label'] == 'negative']
            
            if len(positive_articles) > len(negative_articles) * 1.5:
                insights.append("Overall positive sentiment in recent coverage")
            elif len(negative_articles) > len(positive_articles) * 1.5:
                insights.append("Concerning negative sentiment in recent coverage")
        
        # Analyze urgency
        urgent_events = [event for event in events if event.get('urgency') == 'urgent']
        if urgent_events:
            insights.append(f"{len(urgent_events)} urgent developments require immediate attention")
        
        return insights
    
    def _create_sentiment_overview(self) -> Dict[str, Any]:
        """Create sentiment overview from processed articles"""
        if not hasattr(self, 'current_context') or 'classified_articles' not in self.current_context:
            return {'overall_sentiment': 'neutral', 'confidence': 0.0}
        
        articles = self.current_context['classified_articles']
        sentiments = [article['sentiment']['polarity'] for article in articles]
        
        if sentiments:
            avg_sentiment = sum(sentiments) / len(sentiments)
            
            if avg_sentiment > 0.1:
                overall = 'positive'
            elif avg_sentiment < -0.1:
                overall = 'negative'
            else:
                overall = 'neutral'
            
            return {
                'overall_sentiment': overall,
                'average_polarity': avg_sentiment,
                'confidence': min(1.0, abs(avg_sentiment) * 2),
                'article_count': len(articles)
            }
        
        return {'overall_sentiment': 'neutral', 'confidence': 0.0}
    
    def _generate_recommendations(self, extraction_result: Dict[str, Any]) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        # Based on events
        events = extraction_result.get('key_events', [])
        earnings_events = [e for e in events if e['event_type'] == 'earnings_release']
        if earnings_events:
            recommendations.append("Monitor upcoming earnings announcements closely")
        
        acquisition_events = [e for e in events if e['event_type'] == 'acquisition']
        if acquisition_events:
            recommendations.append("Assess impact of acquisition activities on valuation")
        
        # Based on analyst opinions
        opinions = extraction_result.get('analyst_opinions', [])
        upgrades = [o for o in opinions if o['opinion_type'] == 'upgrade']
        downgrades = [o for o in opinions if o['opinion_type'] == 'downgrade']
        
        if len(upgrades) > len(downgrades):
            recommendations.append("Consider positive analyst sentiment in investment decisions")
        elif len(downgrades) > len(upgrades):
            recommendations.append("Exercise caution given negative analyst sentiment")
        
        # Based on risks
        risks = extraction_result.get('risk_factors', [])
        if len(risks) > 5:
            recommendations.append("Conduct thorough risk assessment given multiple identified concerns")
        
        return recommendations
    
    def _create_risk_assessment(self, extraction_result: Dict[str, Any]) -> Dict[str, Any]:
        """Create risk assessment summary"""
        risks = extraction_result.get('risk_factors', [])
        
        risk_level = 'low'
        if len(risks) > 7:
            risk_level = 'high'
        elif len(risks) > 3:
            risk_level = 'medium'
        
        return {
            'risk_level': risk_level,
            'identified_risks': len(risks),
            'key_risk_areas': risks[:5],  # Top 5 risks
            'risk_mitigation': self._suggest_risk_mitigation(risks)
        }
    
    def _suggest_risk_mitigation(self, risks: List[str]) -> List[str]:
        """Suggest risk mitigation strategies"""
        mitigation_strategies = [
            "Diversify portfolio to reduce concentration risk",
            "Set stop-loss levels to limit downside exposure",
            "Monitor key risk indicators regularly",
            "Consider hedging strategies if appropriate"
        ]
        
        # Add specific strategies based on identified risks
        risk_text = ' '.join(risks).lower()
        
        if 'lawsuit' in risk_text or 'legal' in risk_text:
            mitigation_strategies.append("Monitor legal proceedings and potential financial impact")
        
        if 'competition' in risk_text or 'market share' in risk_text:
            mitigation_strategies.append("Assess competitive positioning and market dynamics")
        
        return mitigation_strategies
    
    def _generate_market_outlook(self, extraction_result: Dict[str, Any]) -> Dict[str, Any]:
        """Generate market outlook based on analysis"""
        opportunities = extraction_result.get('opportunities', [])
        risks = extraction_result.get('risk_factors', [])
        
        # Simple outlook calculation
        opportunity_score = min(10, len(opportunities))
        risk_score = min(10, len(risks))
        
        net_score = opportunity_score - risk_score
        
        if net_score > 3:
            outlook = 'positive'
        elif net_score < -3:
            outlook = 'negative'
        else:
            outlook = 'neutral'
        
        return {
            'outlook': outlook,
            'confidence': min(1.0, abs(net_score) / 5),
            'key_drivers': opportunities[:3],
            'key_concerns': risks[:3]
        }
    
    def _calculate_overall_confidence(self) -> float:
        """Calculate overall confidence in analysis"""
        if not self.chain_steps:
            return 0.0
        
        successful_steps = [step for step in self.chain_steps if step.status == 'success']
        confidence = len(successful_steps) / len(self.chain_steps)
        
        # Adjust based on data quality
        if hasattr(self, 'current_context') and 'classified_articles' in self.current_context:
            articles = self.current_context['classified_articles']
            high_relevance_articles = [a for a in articles if a['relevance_score'] > 0.7]
            
            if articles:
                relevance_boost = len(high_relevance_articles) / len(articles) * 0.3
                confidence = min(1.0, confidence + relevance_boost)
        
        return confidence
    
    def _assess_data_quality(self) -> float:
        """Assess quality of input data"""
        if not hasattr(self, 'current_context') or 'ingested_articles' not in self.current_context:
            return 0.0
        
        articles = self.current_context['ingested_articles']
        
        if not articles:
            return 0.0
        
        # Quality factors
        quality_score = 0.0
        
        # Article count factor
        if len(articles) >= 10:
            quality_score += 0.3
        elif len(articles) >= 5:
            quality_score += 0.2
        else:
            quality_score += 0.1
        
        # Content quality factor
        articles_with_content = [a for a in articles if len(a.get('content', '')) > 100]
        content_ratio = len(articles_with_content) / len(articles)
        quality_score += content_ratio * 0.3
        
        # Source diversity factor
        sources = list(set(article.get('source', 'Unknown') for article in articles))
        if len(sources) > 3:
            quality_score += 0.2
        elif len(sources) > 1:
            quality_score += 0.1
        
        # Recency factor (simplified)
        quality_score += 0.2  # Assume recent data
        
        return min(1.0, quality_score)
    
    def _create_processing_summary(self) -> Dict[str, Any]:
        """Create summary of processing chain"""
        total_time = sum(step.processing_time for step in self.chain_steps)
        successful_steps = [step for step in self.chain_steps if step.status == 'success']
        
        return {
            'total_processing_time': total_time,
            'successful_steps': len(successful_steps),
            'total_steps': len(self.chain_steps),
            'success_rate': len(successful_steps) / len(self.chain_steps) if self.chain_steps else 0,
            'step_details': [
                {
                    'name': step.name,
                    'status': step.status,
                    'processing_time': step.processing_time
                }
                for step in self.chain_steps
            ]
        }

class SpecialistRouter:
    """Implements Routing pattern to direct content to appropriate specialists"""
    
    def __init__(self):
        self.specialists = {}
        self.routing_rules = {}
    
    def register_specialist(self, name: str, specialist: 'AnalysisSpecialist', routing_criteria: Dict[str, Any]):
        """Register a specialist with routing criteria"""
        self.specialists[name] = specialist
        self.routing_rules[name] = routing_criteria
        logger.info(f"Registered specialist: {name}")
    
    def route_analysis(self, symbol: str, analysis_request: Dict[str, Any]) -> Dict[str, Any]:
        """Route analysis request to appropriate specialist(s)"""
        
        logger.info(f"Routing analysis request for {symbol}")
        
        # Determine which specialists should handle this request
        selected_specialists = self._select_specialists(analysis_request)
        
        if not selected_specialists:
            return {
                'symbol': symbol,
                'status': 'error',
                'error': 'No suitable specialists found for request',
                'timestamp': datetime.now().isoformat()
            }
        
        # Execute analysis with selected specialists
        results = {}
        
        for specialist_name in selected_specialists:
            try:
                specialist = self.specialists[specialist_name]
                result = specialist.analyze(symbol, analysis_request)
                results[specialist_name] = result
                logger.info(f"Specialist {specialist_name} completed analysis")
                
            except Exception as e:
                logger.error(f"Error in specialist {specialist_name}: {e}")
                results[specialist_name] = {
                    'status': 'error',
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                }
        
        # Combine results
        combined_result = self._combine_specialist_results(symbol, results, analysis_request)
        
        return combined_result
    
    def _select_specialists(self, analysis_request: Dict[str, Any]) -> List[str]:
        """Select appropriate specialists based on request"""
        
        selected = []
        request_type = analysis_request.get('type', 'general')
        request_focus = analysis_request.get('focus', [])
        
        for specialist_name, criteria in self.routing_rules.items():
            # Check if specialist handles this type of analysis
            if 'analysis_types' in criteria:
                if request_type in criteria['analysis_types'] or 'all' in criteria['analysis_types']:
                    selected.append(specialist_name)
                    continue
            
            # Check if specialist handles any of the focus areas
            if 'focus_areas' in criteria and request_focus:
                if any(focus in criteria['focus_areas'] for focus in request_focus):
                    selected.append(specialist_name)
                    continue
            
            # Check for keyword matches
            if 'keywords' in criteria:
                request_text = json.dumps(analysis_request).lower()
                if any(keyword in request_text for keyword in criteria['keywords']):
                    selected.append(specialist_name)
        
        return selected
    
    def _combine_specialist_results(self, symbol: str, results: Dict[str, Any], 
                                  original_request: Dict[str, Any]) -> Dict[str, Any]:
        """Combine results from multiple specialists"""
        
        combined = {
            'symbol': symbol,
            'status': 'success',
            'specialist_results': results,
            'combined_analysis': {},
            'routing_summary': {
                'specialists_used': list(results.keys()),
                'successful_analyses': len([r for r in results.values() if r.get('status') == 'success']),
                'total_specialists': len(results)
            },
            'timestamp': datetime.now().isoformat()
        }
        
        # Extract key insights from each specialist
        all_insights = []
        all_recommendations = []
        all_risks = []
        
        for specialist_name, result in results.items():
            if result.get('status') == 'success' and 'analysis' in result:
                analysis = result['analysis']
                
                # Collect insights
                if 'insights' in analysis:
                    insights = analysis['insights']
                    if isinstance(insights, list):
                        all_insights.extend(insights)
                    elif isinstance(insights, str):
                        all_insights.append(insights)
                
                # Collect recommendations
                if 'recommendations' in analysis:
                    recommendations = analysis['recommendations']
                    if isinstance(recommendations, list):
                        all_recommendations.extend(recommendations)
                    elif isinstance(recommendations, str):
                        all_recommendations.append(recommendations)
                
                # Collect risks
                if 'risks' in analysis:
                    risks = analysis['risks']
                    if isinstance(risks, list):
                        all_risks.extend(risks)
                    elif isinstance(risks, str):
                        all_risks.append(risks)
        
        # Create combined analysis
        combined['combined_analysis'] = {
            'key_insights': list(set(all_insights))[:10],  # Remove duplicates, limit to 10
            'recommendations': list(set(all_recommendations))[:10],
            'risk_factors': list(set(all_risks))[:10],
            'consensus_view': self._generate_consensus_view(results),
            'confidence_score': self._calculate_combined_confidence(results)
        }
        
        return combined
    
    def _generate_consensus_view(self, results: Dict[str, Any]) -> str:
        """Generate consensus view from specialist results"""
        
        successful_results = [r for r in results.values() if r.get('status') == 'success']
        
        if not successful_results:
            return "Insufficient data for consensus view"
        
        # Simple consensus generation (in practice, this would be more sophisticated)
        positive_indicators = 0
        negative_indicators = 0
        
        for result in successful_results:
            analysis = result.get('analysis', {})
            
            # Check for positive/negative sentiment in recommendations
            recommendations = analysis.get('recommendations', [])
            if isinstance(recommendations, list):
                for rec in recommendations:
                    if isinstance(rec, str):
                        rec_lower = rec.lower()
                        if any(word in rec_lower for word in ['buy', 'positive', 'strong', 'good']):
                            positive_indicators += 1
                        elif any(word in rec_lower for word in ['sell', 'negative', 'weak', 'poor']):
                            negative_indicators += 1
        
        if positive_indicators > negative_indicators:
            return "Specialists generally positive on prospects"
        elif negative_indicators > positive_indicators:
            return "Specialists express caution about prospects"
        else:
            return "Mixed views among specialists, requires careful consideration"
    
    def _calculate_combined_confidence(self, results: Dict[str, Any]) -> float:
        """Calculate combined confidence score"""
        
        successful_results = [r for r in results.values() if r.get('status') == 'success']
        
        if not successful_results:
            return 0.0
        
        # Base confidence on success rate
        success_rate = len(successful_results) / len(results)
        
        # Adjust based on individual confidence scores
        confidence_scores = []
        for result in successful_results:
            if 'confidence_score' in result:
                confidence_scores.append(result['confidence_score'])
        
        if confidence_scores:
            avg_confidence = sum(confidence_scores) / len(confidence_scores)
            combined_confidence = (success_rate * 0.5) + (avg_confidence * 0.5)
        else:
            combined_confidence = success_rate
        
        return combined_confidence

class AnalysisSpecialist(ABC):
    """Abstract base class for analysis specialists"""
    
    @abstractmethod
    def analyze(self, symbol: str, request: Dict[str, Any]) -> Dict[str, Any]:
        """Perform specialized analysis"""
        pass
    
    @abstractmethod
    def get_specialty(self) -> str:
        """Return the specialty of this analyst"""
        pass

class EarningsSpecialist(AnalysisSpecialist):
    """Specialist for earnings analysis"""
    
    def analyze(self, symbol: str, request: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze earnings-related information"""
        
        try:
            # Simulate earnings analysis
            analysis = {
                'earnings_trend': 'positive',
                'eps_growth': '12% YoY',
                'revenue_growth': '8% YoY',
                'margin_analysis': 'Improving gross margins',
                'guidance': 'Management raised full-year guidance',
                'insights': [
                    'Strong earnings momentum continues',
                    'Revenue growth accelerating',
                    'Margin expansion indicates operational efficiency'
                ],
                'recommendations': [
                    'Monitor quarterly earnings closely',
                    'Consider position ahead of next earnings'
                ],
                'risks': [
                    'High expectations may lead to volatility',
                    'Margin pressure from competition'
                ]
            }
            
            return {
                'status': 'success',
                'specialist': 'earnings',
                'analysis': analysis,
                'confidence_score': 0.85,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'specialist': 'earnings',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def get_specialty(self) -> str:
        return "earnings_analysis"

class NewsSpecialist(AnalysisSpecialist):
    """Specialist for news and sentiment analysis"""
    
    def analyze(self, symbol: str, request: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze news and sentiment"""
        
        try:
            # Simulate news analysis
            analysis = {
                'sentiment_score': 0.65,
                'sentiment_label': 'positive',
                'news_volume': 'high',
                'key_themes': ['product launch', 'market expansion', 'partnership'],
                'media_coverage': 'Predominantly positive coverage',
                'insights': [
                    'Recent product launch generating positive buzz',
                    'Strategic partnerships expanding market reach',
                    'Media sentiment strongly positive'
                ],
                'recommendations': [
                    'Leverage positive sentiment for entry timing',
                    'Monitor news flow for sentiment shifts'
                ],
                'risks': [
                    'Sentiment can change rapidly',
                    'High expectations from positive coverage'
                ]
            }
            
            return {
                'status': 'success',
                'specialist': 'news',
                'analysis': analysis,
                'confidence_score': 0.78,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'specialist': 'news',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def get_specialty(self) -> str:
        return "news_sentiment_analysis"

class MarketSpecialist(AnalysisSpecialist):
    """Specialist for market and technical analysis"""
    
    def analyze(self, symbol: str, request: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze market conditions and technical indicators"""
        
        try:
            # Simulate market analysis
            analysis = {
                'market_trend': 'bullish',
                'technical_indicators': {
                    'RSI': 'neutral (45)',
                    'MACD': 'bullish crossover',
                    'moving_averages': 'above 50-day MA'
                },
                'volume_analysis': 'Above average volume',
                'support_resistance': {
                    'support': '$45.20',
                    'resistance': '$52.80'
                },
                'insights': [
                    'Technical momentum building',
                    'Volume confirms price movement',
                    'Breaking above key resistance levels'
                ],
                'recommendations': [
                    'Watch for breakout above resistance',
                    'Use support levels for entry points'
                ],
                'risks': [
                    'Market volatility could impact momentum',
                    'Broader market conditions matter'
                ]
            }
            
            return {
                'status': 'success',
                'specialist': 'market',
                'analysis': analysis,
                'confidence_score': 0.72,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'specialist': 'market',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def get_specialty(self) -> str:
        return "market_technical_analysis"

class EvaluatorOptimizer:
    """Implements Evaluator-Optimizer pattern for quality assessment and refinement"""
    
    def __init__(self):
        self.evaluation_criteria = {
            'completeness': 0.25,
            'accuracy': 0.30,
            'relevance': 0.25,
            'actionability': 0.20
        }
        self.optimization_strategies = {}
    
    def evaluate_and_optimize(self, analysis: Dict[str, Any], context: Dict[str, Any], 
                            max_iterations: int = 3) -> Dict[str, Any]:
        """Evaluate analysis quality and optimize through iterations"""
        
        logger.info("Starting evaluation and optimization process")
        
        current_analysis = analysis.copy()
        optimization_history = []
        
        for iteration in range(max_iterations):
            logger.info(f"Optimization iteration {iteration + 1}/{max_iterations}")
            
            # Evaluate current analysis
            evaluation = self._evaluate_analysis(current_analysis, context)
            
            optimization_history.append({
                'iteration': iteration + 1,
                'quality_score': evaluation['overall_score'],
                'evaluation_details': evaluation,
                'timestamp': datetime.now().isoformat()
            })
            
            # Check if quality is acceptable
            if evaluation['overall_score'] >= 0.8:
                logger.info(f"Quality threshold met at iteration {iteration + 1}")
                break
            
            # Optimize based on evaluation feedback
            optimized_analysis = self._optimize_analysis(current_analysis, evaluation, context)
            
            # Check if optimization made improvements
            if optimized_analysis != current_analysis:
                current_analysis = optimized_analysis
                logger.info(f"Analysis optimized in iteration {iteration + 1}")
            else:
                logger.info(f"No further optimization possible at iteration {iteration + 1}")
                break
        
        # Final evaluation
        final_evaluation = self._evaluate_analysis(current_analysis, context)
        
        return {
            'optimized_analysis': current_analysis,
            'final_evaluation': final_evaluation,
            'optimization_history': optimization_history,
            'improvement_achieved': final_evaluation['overall_score'] - optimization_history[0]['quality_score'],
            'iterations_performed': len(optimization_history),
            'timestamp': datetime.now().isoformat()
        }
    
    def _evaluate_analysis(self, analysis: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate analysis quality across multiple dimensions"""
        
        scores = {}
        feedback = {}
        
        # Completeness evaluation
        completeness_score, completeness_feedback = self._evaluate_completeness(analysis)
        scores['completeness'] = completeness_score
        feedback['completeness'] = completeness_feedback
        
        # Accuracy evaluation
        accuracy_score, accuracy_feedback = self._evaluate_accuracy(analysis, context)
        scores['accuracy'] = accuracy_score
        feedback['accuracy'] = accuracy_feedback
        
        # Relevance evaluation
        relevance_score, relevance_feedback = self._evaluate_relevance(analysis, context)
        scores['relevance'] = relevance_score
        feedback['relevance'] = relevance_feedback
        
        # Actionability evaluation
        actionability_score, actionability_feedback = self._evaluate_actionability(analysis)
        scores['actionability'] = actionability_score
        feedback['actionability'] = actionability_feedback
        
        # Calculate overall score
        overall_score = sum(scores[criterion] * weight 
                          for criterion, weight in self.evaluation_criteria.items())
        
        return {
            'overall_score': overall_score,
            'dimension_scores': scores,
            'feedback': feedback,
            'strengths': self._identify_strengths(scores, feedback),
            'weaknesses': self._identify_weaknesses(scores, feedback),
            'improvement_suggestions': self._generate_improvement_suggestions(scores, feedback)
        }
    
    def _evaluate_completeness(self, analysis: Dict[str, Any]) -> Tuple[float, str]:
        """Evaluate completeness of analysis"""
        
        required_sections = [
            'summary', 'key_insights', 'recommendations', 'risks', 
            'opportunities', 'market_outlook'
        ]
        
        present_sections = []
        for section in required_sections:
            if section in analysis and analysis[section]:
                present_sections.append(section)
        
        completeness_score = len(present_sections) / len(required_sections)
        
        if completeness_score >= 0.9:
            feedback = "Analysis is comprehensive with all key sections present"
        elif completeness_score >= 0.7:
            feedback = f"Analysis is mostly complete, missing: {set(required_sections) - set(present_sections)}"
        else:
            feedback = f"Analysis lacks several key sections: {set(required_sections) - set(present_sections)}"
        
        return completeness_score, feedback
    
    def _evaluate_accuracy(self, analysis: Dict[str, Any], context: Dict[str, Any]) -> Tuple[float, str]:
        """Evaluate accuracy of analysis"""
        
        accuracy_score = 0.8  # Base score
        feedback_points = []
        
        # Check for data consistency
        if 'key_insights' in analysis:
            insights = analysis['key_insights']
            if isinstance(insights, list) and len(insights) > 0:
                accuracy_score += 0.1
            else:
                feedback_points.append("Insights section needs more substantial content")
                accuracy_score -= 0.1
        
        # Check for logical consistency between sections
        if 'recommendations' in analysis and 'risks' in analysis:
            recommendations = analysis['recommendations']
            risks = analysis['risks']
            
            if isinstance(recommendations, list) and isinstance(risks, list):
                if len(recommendations) > 0 and len(risks) > 0:
                    accuracy_score += 0.1
                else:
                    feedback_points.append("Recommendations and risks should be balanced")
                    accuracy_score -= 0.1
        
        accuracy_score = max(0.0, min(1.0, accuracy_score))
        
        if feedback_points:
            feedback = "; ".join(feedback_points)
        else:
            feedback = "Analysis appears accurate and consistent"
        
        return accuracy_score, feedback
    
    def _evaluate_relevance(self, analysis: Dict[str, Any], context: Dict[str, Any]) -> Tuple[float, str]:
        """Evaluate relevance to objectives"""
        
        if 'objectives' not in context:
            return 0.7, "No specific objectives provided for relevance assessment"
        
        objectives = context['objectives']
        analysis_text = json.dumps(analysis).lower()
        
        relevant_matches = 0
        total_objectives = len(objectives)
        
        for objective in objectives:
            objective_keywords = objective.lower().split()
            matches = sum(1 for keyword in objective_keywords if keyword in analysis_text)
            
            if matches > 0:
                relevant_matches += 1
        
        relevance_score = relevant_matches / total_objectives if total_objectives > 0 else 0.5
        
        if relevance_score >= 0.8:
            feedback = "Analysis is highly relevant to stated objectives"
        elif relevance_score >= 0.6:
            feedback = "Analysis addresses most objectives adequately"
        else:
            feedback = "Analysis could be more focused on stated objectives"
        
        return relevance_score, feedback
    
    def _evaluate_actionability(self, analysis: Dict[str, Any]) -> Tuple[float, str]:
        """Evaluate actionability of analysis"""
        
        actionable_elements = 0
        total_elements = 0
        
        # Check recommendations
        if 'recommendations' in analysis:
            recommendations = analysis['recommendations']
            if isinstance(recommendations, list):
                total_elements += 1
                actionable_keywords = ['buy', 'sell', 'hold', 'monitor', 'consider', 'avoid', 'target']
                
                for rec in recommendations:
                    if isinstance(rec, str) and any(keyword in rec.lower() for keyword in actionable_keywords):
                        actionable_elements += 1
                        break
        
        # Check market outlook
        if 'market_outlook' in analysis:
            outlook = analysis['market_outlook']
            total_elements += 1
            
            if isinstance(outlook, dict) and 'outlook' in outlook:
                if outlook['outlook'] in ['positive', 'negative', 'bullish', 'bearish']:
                    actionable_elements += 1
            elif isinstance(outlook, str) and len(outlook) > 10:
                actionable_elements += 1
        
        # Check for specific targets or levels
        analysis_text = json.dumps(analysis).lower()
        if any(term in analysis_text for term in ['target', 'level', 'price', '$']):
            actionable_elements += 1
            total_elements += 1
        
        actionability_score = actionable_elements / total_elements if total_elements > 0 else 0.0
        
        if actionability_score >= 0.7:
            feedback = "Analysis provides clear actionable insights"
        elif actionability_score >= 0.4:
            feedback = "Analysis provides some actionable guidance"
        else:
            feedback = "Analysis needs more specific actionable recommendations"
        
        return actionability_score, feedback
    
    def _identify_strengths(self, scores: Dict[str, float], feedback: Dict[str, str]) -> List[str]:
        """Identify strengths in the analysis"""
        
        strengths = []
        
        for dimension, score in scores.items():
            if score >= 0.8:
                strengths.append(f"Strong {dimension}: {feedback[dimension]}")
        
        return strengths
    
    def _identify_weaknesses(self, scores: Dict[str, float], feedback: Dict[str, str]) -> List[str]:
        """Identify weaknesses in the analysis"""
        
        weaknesses = []
        
        for dimension, score in scores.items():
            if score < 0.6:
                weaknesses.append(f"Weak {dimension}: {feedback[dimension]}")
        
        return weaknesses
    
    def _generate_improvement_suggestions(self, scores: Dict[str, float], feedback: Dict[str, str]) -> List[str]:
        """Generate specific improvement suggestions"""
        
        suggestions = []
        
        if scores['completeness'] < 0.7:
            suggestions.append("Add missing analysis sections to improve completeness")
        
        if scores['accuracy'] < 0.7:
            suggestions.append("Review data consistency and logical flow between sections")
        
        if scores['relevance'] < 0.7:
            suggestions.append("Focus analysis more closely on stated objectives")
        
        if scores['actionability'] < 0.7:
            suggestions.append("Include more specific recommendations and actionable insights")
        
        return suggestions
    
    def _optimize_analysis(self, analysis: Dict[str, Any], evaluation: Dict[str, Any], 
                         context: Dict[str, Any]) -> Dict[str, Any]:
        """Optimize analysis based on evaluation feedback"""
        
        optimized_analysis = analysis.copy()
        
        # Address completeness issues
        if evaluation['dimension_scores']['completeness'] < 0.7:
            optimized_analysis = self._improve_completeness(optimized_analysis)
        
        # Address actionability issues
        if evaluation['dimension_scores']['actionability'] < 0.7:
            optimized_analysis = self._improve_actionability(optimized_analysis)
        
        # Address relevance issues
        if evaluation['dimension_scores']['relevance'] < 0.7 and 'objectives' in context:
            optimized_analysis = self._improve_relevance(optimized_analysis, context['objectives'])
        
        return optimized_analysis
    
    def _improve_completeness(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Improve completeness of analysis"""
        
        improved_analysis = analysis.copy()
        
        # Add missing summary
        if 'summary' not in improved_analysis or not improved_analysis['summary']:
            improved_analysis['summary'] = "Comprehensive analysis of investment opportunity with multiple factors considered"
        
        # Add missing key insights
        if 'key_insights' not in improved_analysis or not improved_analysis['key_insights']:
            improved_analysis['key_insights'] = [
                "Market conditions present both opportunities and challenges",
                "Company fundamentals require careful evaluation",
                "Risk-reward profile needs assessment"
            ]
        
        # Add missing recommendations
        if 'recommendations' not in improved_analysis or not improved_analysis['recommendations']:
            improved_analysis['recommendations'] = [
                "Conduct thorough due diligence before investment decisions",
                "Monitor key performance indicators regularly",
                "Consider portfolio diversification strategies"
            ]
        
        # Add missing risks
        if 'risks' not in improved_analysis or not improved_analysis['risks']:
            improved_analysis['risks'] = [
                "Market volatility may impact performance",
                "Company-specific risks require monitoring",
                "Economic conditions could affect outcomes"
            ]
        
        # Add missing opportunities
        if 'opportunities' not in improved_analysis or not improved_analysis['opportunities']:
            improved_analysis['opportunities'] = [
                "Market trends may create favorable conditions",
                "Strategic initiatives could drive growth",
                "Competitive positioning may improve"
            ]
        
        # Add missing market outlook
        if 'market_outlook' not in improved_analysis or not improved_analysis['market_outlook']:
            improved_analysis['market_outlook'] = {
                'outlook': 'neutral',
                'confidence': 0.6,
                'key_factors': ['market conditions', 'company performance', 'economic environment']
            }
        
        return improved_analysis
    
    def _improve_actionability(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Improve actionability of analysis"""
        
        improved_analysis = analysis.copy()
        
        # Enhance recommendations with specific actions
        if 'recommendations' in improved_analysis:
            recommendations = improved_analysis['recommendations']
            if isinstance(recommendations, list):
                enhanced_recommendations = []
                
                for rec in recommendations:
                    if isinstance(rec, str):
                        # Make recommendations more specific
                        if 'monitor' in rec.lower():
                            enhanced_recommendations.append(f"{rec} - Set up alerts for key metrics")
                        elif 'consider' in rec.lower():
                            enhanced_recommendations.append(f"{rec} - Evaluate within 30 days")
                        else:
                            enhanced_recommendations.append(rec)
                    else:
                        enhanced_recommendations.append(rec)
                
                # Add specific action items
                enhanced_recommendations.extend([
                    "Set price targets based on analysis",
                    "Define stop-loss levels for risk management",
                    "Schedule regular review dates"
                ])
                
                improved_analysis['recommendations'] = enhanced_recommendations
        
        # Add specific targets to market outlook
        if 'market_outlook' in improved_analysis:
            outlook = improved_analysis['market_outlook']
            if isinstance(outlook, dict):
                outlook['action_items'] = [
                    "Monitor key indicators weekly",
                    "Review position sizing monthly",
                    "Reassess strategy quarterly"
                ]
        
        return improved_analysis
    
    def _improve_relevance(self, analysis: Dict[str, Any], objectives: List[str]) -> Dict[str, Any]:
        """Improve relevance to objectives"""
        
        improved_analysis = analysis.copy()
        
        # Add objective-specific insights
        objective_insights = []
        for objective in objectives:
            if 'valuation' in objective.lower():
                objective_insights.append("Valuation metrics suggest careful evaluation needed")
            elif 'growth' in objective.lower():
                objective_insights.append("Growth prospects require assessment of market dynamics")
            elif 'risk' in objective.lower():
                objective_insights.append("Risk factors identified require mitigation strategies")
        
        if objective_insights:
            if 'key_insights' in improved_analysis:
                if isinstance(improved_analysis['key_insights'], list):
                    improved_analysis['key_insights'].extend(objective_insights)
            else:
                improved_analysis['key_insights'] = objective_insights
        
        # Add objective-focused summary
        objective_summary = f"Analysis addresses {len(objectives)} key objectives: " + ", ".join(objectives[:3])
        if 'summary' in improved_analysis:
            improved_analysis['summary'] = f"{objective_summary}. {improved_analysis['summary']}"
        else:
            improved_analysis['summary'] = objective_summary
        
        return improved_analysis
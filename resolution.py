"""
Resolution Theorem Prover Module
Unit II: Logic - Resolution Algorithm for Investment Decision
"""

class ResolutionEngine:
    """Implements resolution algorithm to check if investment is allowed"""
    
    def __init__(self, knowledge_base, facts):
        """
        Args:
            knowledge_base (list): List of clause dictionaries
            facts (dict): Dictionary of stock facts
        """
        self.knowledge_base = knowledge_base
        self.facts = facts
        self.resolution_steps = []  # Track resolution process
    
    def check_investment(self, ticker):
        """
        Check if investing in a stock is allowed based on rules
        Uses resolution to prove/disprove Invest(ticker)
        
        Args:
            ticker (str): Stock ticker symbol
        
        Returns:
            dict: Decision with reasoning
        """
        self.resolution_steps = []
        
        print(f"\n{'='*60}")
        print(f"RESOLUTION: Can we Invest({ticker})?")
        print(f"{'='*60}")
        
        # Get facts about this stock
        stock_facts = self.facts.get(ticker)
        if not stock_facts:
            return {
                'allowed': False,
                'reason': f'No information available about {ticker}',
                'steps': []
            }
        
        print(f"\nFacts about {ticker}:")
        for key, value in stock_facts.items():
            if key not in ['sector', 'volatility', 'price']:
                print(f"  {key}({ticker}) = {value}")
        
        # Check each rule
        violations = []
        
        for i, rule in enumerate(self.knowledge_base, 1):
            print(f"\n--- Checking Rule {i}: {rule['description']} ---")
            
            violation = self._check_rule(ticker, rule, stock_facts)
            
            if violation:
                violations.append(violation)
                self.resolution_steps.append({
                    'rule': rule['description'],
                    'result': 'VIOLATED',
                    'reasoning': violation
                })
            else:
                self.resolution_steps.append({
                    'rule': rule['description'],
                    'result': 'PASSED',
                    'reasoning': 'Rule satisfied'
                })
        
        # Final decision
        if violations:
            print(f"\n{'='*60}")
            print(f"DECISION: ❌ CANNOT INVEST in {ticker}")
            print(f"{'='*60}")
            for v in violations:
                print(f"  • {v}")
            
            return {
                'allowed': False,
                'ticker': ticker,
                'reason': violations[0],  # Primary violation
                'all_violations': violations,
                'steps': self.resolution_steps
            }
        else:
            print(f"\n{'='*60}")
            print(f"DECISION: ✓ CAN INVEST in {ticker}")
            print(f"{'='*60}")
            print(f"  All safety rules passed!")
            
            return {
                'allowed': True,
                'ticker': ticker,
                'reason': 'All safety rules satisfied',
                'all_violations': [],
                'steps': self.resolution_steps
            }
    
    def _check_rule(self, ticker, rule, stock_facts):
        """
        Check a single rule against stock facts
        
        Returns:
            str: Violation message if rule violated, None otherwise
        """
        rule_type = rule['type']
        
        if rule_type == 'never_sector':
            # Rule: ¬Invest(X) ∨ ¬Oil(X)
            # If Oil(X) is TRUE, then Invest(X) must be FALSE
            sector = rule['sector']
            
            if stock_facts.get(sector, False):
                print(f"  {sector}({ticker}) = TRUE")
                print(f"  Clause: ~Invest({ticker}) ∨ ~{sector}({ticker})")
                print(f"  Since {sector}({ticker}) is TRUE, ~Invest({ticker}) must be TRUE")
                print(f"  Therefore: Invest({ticker}) = FALSE")
                print(f"  ❌ VIOLATION: Cannot invest in {sector} stocks")
                return f"Stock is in prohibited sector: {sector}"
            else:
                print(f"  {sector}({ticker}) = FALSE")
                print(f"  ✓ Rule satisfied (not in {sector} sector)")
                return None
        
        elif rule_type == 'only_if_low_volatility':
            # Rule: ¬Invest(X) ∨ LowVolatility(X)
            # If LowVolatility(X) is FALSE, then Invest(X) must be FALSE
            threshold = rule['threshold']
            is_low_vol = stock_facts.get('LowVolatility', False)
            actual_vol = stock_facts.get('volatility', 0)
            
            if not is_low_vol:
                print(f"  LowVolatility({ticker}) = FALSE (vol={actual_vol:.3f} > {threshold})")
                print(f"  Clause: ~Invest({ticker}) ∨ LowVolatility({ticker})")
                print(f"  Since LowVolatility({ticker}) is FALSE, ~Invest({ticker}) must be TRUE")
                print(f"  Therefore: Invest({ticker}) = FALSE")
                print(f"  ❌ VIOLATION: Volatility too high")
                return f"Volatility {actual_vol:.1%} exceeds limit {threshold:.1%}"
            else:
                print(f"  LowVolatility({ticker}) = TRUE (vol={actual_vol:.3f} < {threshold})")
                print(f"  ✓ Rule satisfied")
                return None
        
        elif rule_type == 'require_sector':
            # Rule: ¬Invest(X) ∨ Tech(X)
            # If Tech(X) is FALSE, then Invest(X) must be FALSE
            required_sector = rule['sector']
            is_in_sector = stock_facts.get(required_sector, False)
            actual_sector = stock_facts.get('sector', 'Unknown')
            
            if not is_in_sector:
                print(f"  {required_sector}({ticker}) = FALSE (actual: {actual_sector})")
                print(f"  Clause: ~Invest({ticker}) ∨ {required_sector}({ticker})")
                print(f"  Since {required_sector}({ticker}) is FALSE, ~Invest({ticker}) must be TRUE")
                print(f"  Therefore: Invest({ticker}) = FALSE")
                print(f"  ❌ VIOLATION: Not in required sector")
                return f"Stock must be in {required_sector} sector (actual: {actual_sector})"
            else:
                print(f"  {required_sector}({ticker}) = TRUE")
                print(f"  ✓ Rule satisfied")
                return None
        
        elif rule_type == 'minimum_price':
            # Rule: ¬Invest(X) ∨ HighPrice(X)
            min_price = rule['min_price']
            is_high_price = stock_facts.get('HighPrice', False)
            actual_price = stock_facts.get('price', 0)
            
            if not is_high_price:
                print(f"  HighPrice({ticker}) = FALSE (price=${actual_price:.2f} < ${min_price})")
                print(f"  Clause: ~Invest({ticker}) ∨ HighPrice({ticker})")
                print(f"  Since HighPrice({ticker}) is FALSE, ~Invest({ticker}) must be TRUE")
                print(f"  Therefore: Invest({ticker}) = FALSE")
                print(f"  ❌ VIOLATION: Price too low")
                return f"Price ${actual_price:.2f} below minimum ${min_price}"
            else:
                print(f"  HighPrice({ticker}) = TRUE (price=${actual_price:.2f} > ${min_price})")
                print(f"  ✓ Rule satisfied")
                return None
        
        return None
    
    def get_resolution_proof(self):
        """Return the complete resolution proof steps"""
        return self.resolution_steps


# Test the module
if __name__ == "__main__":
    from clause_converter import ClauseConverter
    
    print("="*60)
    print("TESTING RESOLUTION ENGINE")
    print("="*60)
    
    # Setup knowledge base
    converter = ClauseConverter()
    converter.add_rule('never_sector', sector='Oil')
    converter.add_rule('only_if_low_volatility', threshold=0.25)
    
    # Add stock facts
    converter.add_fact('AAPL', 'Tech', 0.22, 175.50)
    converter.add_fact('XOM', 'Oil', 0.18, 110.20)
    converter.add_fact('TSLA', 'Auto', 0.35, 245.00)
    
    # Create resolution engine
    engine = ResolutionEngine(
        converter.get_knowledge_base(),
        converter.facts
    )
    
    # Test Case 1: Should PASS (Tech, Low volatility)
    print("\n" + "🔍 TEST CASE 1: AAPL (Tech, Low Vol)")
    result1 = engine.check_investment('AAPL')
    
    # Test Case 2: Should FAIL (Oil sector)
    print("\n" + "🔍 TEST CASE 2: XOM (Oil)")
    result2 = engine.check_investment('XOM')
    
    # Test Case 3: Should FAIL (High volatility)
    print("\n" + "🔍 TEST CASE 3: TSLA (High Vol)")
    result3 = engine.check_investment('TSLA')
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"AAPL: {'✓ ALLOWED' if result1['allowed'] else '❌ DENIED'} - {result1['reason']}")
    print(f"XOM:  {'✓ ALLOWED' if result2['allowed'] else '❌ DENIED'} - {result2['reason']}")
    print(f"TSLA: {'✓ ALLOWED' if result3['allowed'] else '❌ DENIED'} - {result3['reason']}")
"""
Clause Converter Module - Converts user safety rules to clause form
Unit II: Logic - Clause Form Representation
"""

from sympy import symbols, Or, And, Not, simplify_logic
from sympy.logic.boolalg import to_cnf

class ClauseConverter:
    """Converts natural language investment rules to clause form"""
    
    def __init__(self):
        self.knowledge_base = []  # List of clauses
        self.facts = {}  # Stock facts (sector, volatility, etc.)
        
    def add_rule(self, rule_type, **kwargs):
        """
        Add a safety rule to the knowledge base
        
        Args:
            rule_type (str): Type of rule
                - 'never_sector': Never invest in a sector
                - 'only_if_low_volatility': Only invest if volatility is low
                - 'require_sector': Only invest in specific sector
                - 'custom': Custom logical rule
            
            **kwargs: Rule parameters
        
        Returns:
            dict: Clause representation
        """
        
        if rule_type == 'never_sector':
            # Rule: "Never invest in Oil"
            # Logic: ¬Invest(X) ∨ ¬Oil(X)
            # Meaning: "If X is Oil, then don't invest in X"
            sector = kwargs.get('sector')
            clause = {
                'type': 'never_sector',
                'sector': sector,
                'logic': f'¬Invest(X) ∨ ¬{sector}(X)',
                'clause_form': [f'~Invest(X)', f'~{sector}(X)'],
                'description': f'Never invest in {sector} stocks'
            }
            self.knowledge_base.append(clause)
            print(f"✓ Added rule: {clause['description']}")
            return clause
            
        elif rule_type == 'only_if_low_volatility':
            # Rule: "Only invest if volatility < 30%"
            # Logic: ¬Invest(X) ∨ LowVolatility(X)
            threshold = kwargs.get('threshold', 0.30)
            clause = {
                'type': 'only_if_low_volatility',
                'threshold': threshold,
                'logic': '¬Invest(X) ∨ LowVolatility(X)',
                'clause_form': ['~Invest(X)', 'LowVolatility(X)'],
                'description': f'Only invest if volatility < {threshold*100}%'
            }
            self.knowledge_base.append(clause)
            print(f"✓ Added rule: {clause['description']}")
            return clause
            
        elif rule_type == 'require_sector':
            # Rule: "Only invest in Tech"
            # Logic: ¬Invest(X) ∨ Tech(X)
            sector = kwargs.get('sector')
            clause = {
                'type': 'require_sector',
                'sector': sector,
                'logic': f'¬Invest(X) ∨ {sector}(X)',
                'clause_form': ['~Invest(X)', f'{sector}(X)'],
                'description': f'Only invest in {sector} stocks'
            }
            self.knowledge_base.append(clause)
            print(f"✓ Added rule: {clause['description']}")
            return clause
            
        elif rule_type == 'minimum_price':
            # Rule: "Only invest if price > $50"
            # Logic: ¬Invest(X) ∨ HighPrice(X)
            min_price = kwargs.get('min_price')
            clause = {
                'type': 'minimum_price',
                'min_price': min_price,
                'logic': '¬Invest(X) ∨ HighPrice(X)',
                'clause_form': ['~Invest(X)', 'HighPrice(X)'],
                'description': f'Only invest if price > ${min_price}'
            }
            self.knowledge_base.append(clause)
            print(f"✓ Added rule: {clause['description']}")
            return clause
        
        else:
            print(f"❌ Unknown rule type: {rule_type}")
            return None
    
    def add_fact(self, ticker, sector, volatility, price):
        """
        Add facts about a stock
        
        Args:
            ticker (str): Stock ticker
            sector (str): Stock sector
            volatility (float): Volatility value
            price (float): Current price
        """
        self.facts[ticker] = {
            'sector': sector,
            'volatility': volatility,
            'price': price,
            f'{sector}': True,  # e.g., Oil(XOM) = True
            'LowVolatility': volatility < 0.30,
            'HighPrice': price > 50
        }
        print(f"✓ Added facts for {ticker}: {sector}, Vol={volatility:.3f}, Price=${price:.2f}")
    
    def get_knowledge_base(self):
        """Return all rules in the knowledge base"""
        return self.knowledge_base
    
    def get_facts(self, ticker):
        """Get facts about a specific stock"""
        return self.facts.get(ticker, None)
    
    def display_knowledge_base(self):
        """Display all rules in human-readable format"""
        print("\n" + "="*60)
        print("KNOWLEDGE BASE - SAFETY RULES")
        print("="*60)
        
        if not self.knowledge_base:
            print("(Empty - No rules added)")
            return
        
        for i, clause in enumerate(self.knowledge_base, 1):
            print(f"\nRule {i}: {clause['description']}")
            print(f"  Logic Form: {clause['logic']}")
            print(f"  Clause Form: {' ∨ '.join(clause['clause_form'])}")
    
    def display_facts(self):
        """Display all stock facts"""
        print("\n" + "="*60)
        print("FACTS - STOCK INFORMATION")
        print("="*60)
        
        if not self.facts:
            print("(Empty - No facts added)")
            return
        
        for ticker, facts in self.facts.items():
            print(f"\n{ticker}:")
            for key, value in facts.items():
                print(f"  {key}: {value}")
    
    def convert_to_cnf_example(self, formula_str):
        """
        Example: Convert a complex formula to CNF using SymPy
        This is for demonstration purposes
        
        Args:
            formula_str (str): Logical formula
        
        Returns:
            CNF form
        """
        # Define symbols
        A, B, C = symbols('A B C')
        
        # Example formulas
        examples = {
            'implies': Or(Not(A), B),  # A → B
            'and_or': And(A, Or(B, C)),  # A ∧ (B ∨ C)
            'complex': Or(And(A, B), And(Not(A), C))  # (A ∧ B) ∨ (¬A ∧ C)
        }
        
        if formula_str in examples:
            formula = examples[formula_str]
            cnf = to_cnf(formula)
            print(f"\nOriginal: {formula}")
            print(f"CNF: {cnf}")
            return cnf
        else:
            print(f"Example '{formula_str}' not found")
            return None


# Test the module
if __name__ == "__main__":
    print("="*60)
    print("TESTING CLAUSE CONVERTER")
    print("="*60)
    
    converter = ClauseConverter()
    
    # Add some safety rules
    print("\n--- Adding Safety Rules ---")
    converter.add_rule('never_sector', sector='Oil')
    converter.add_rule('only_if_low_volatility', threshold=0.25)
    converter.add_rule('require_sector', sector='Tech')
    converter.add_rule('minimum_price', min_price=100)
    
    # Add facts about stocks
    print("\n--- Adding Stock Facts ---")
    converter.add_fact('AAPL', 'Tech', 0.22, 175.50)
    converter.add_fact('XOM', 'Oil', 0.18, 110.20)
    converter.add_fact('MSFT', 'Tech', 0.20, 380.75)
    converter.add_fact('CVX', 'Oil', 0.35, 155.00)
    
    # Display knowledge base
    converter.display_knowledge_base()
    
    # Display facts
    converter.display_facts()
    
    # CNF conversion example
    print("\n--- CNF Conversion Examples ---")
    converter.convert_to_cnf_example('implies')
    converter.convert_to_cnf_example('complex')
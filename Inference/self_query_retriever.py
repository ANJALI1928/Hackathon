import ast
import json

class KeywordHashing:
    def __init__(self):
        self.data = {}

    def hash_function(self, key1, key2):
        return hash((key1, key2))

    def store_value(self, key1, key2, value):
        self.data[(key1, key2)] = value

    def get_values(self, key1, key2):
        return self.data.get((key1, key2))


class SelfQueryRetriever(KeywordHashing):

    def __init__(self, llm, metadatas) -> None:
        super().__init__()
        self.LLM = llm
        self.METADATA = metadatas


    def define_metadata_attributes(self):
        from langchain.chains.query_constructor.base import AttributeInfo
        
        metadata_field_info = [
            AttributeInfo(
                name="source",
                description="The filename/filepath of the source file",
                type="string",
            ),
            AttributeInfo(
                name="page",
                description="page number of the page content",
                type="string",
            ),
            AttributeInfo(
                name="File Type",
                description="File directory from which the document is extracted",
                type="string",
            ),
            AttributeInfo(
                name="Case Name",
                description="Name of Case",
                type="string",
            ),
            AttributeInfo(
                name="Case Number",
                description="Case number",
                type="string",
            ),
            AttributeInfo(
                name="idx",
                description="iterative index",
                type="integer",
            ),
            AttributeInfo(
                name="Project Year",
                description="year when project started",
                type="integer",
            )
        ]
        return metadata_field_info


    def define_query_constructor(self):
        from langchain.chains.query_constructor.base import StructuredQueryOutputParser, get_query_constructor_prompt
        
        document_content_description = "Different judgements and record of proceedings for the Supreme Court of India"
        
        metadata_field_info = self.define_metadata_attributes()
        prompt = get_query_constructor_prompt(
            document_content_description,
            metadata_field_info,
            enable_limit = True,
        )
        output_parser = StructuredQueryOutputParser.from_components()
        query_constructor = prompt | self.LLM | output_parser

        return query_constructor


    def find_similar_words(self, attribute, keyword):
        from langchain.schema import HumanMessage, SystemMessage

        keyword_hased = super().get_values(attribute, keyword)
        
        # If the (Attribute Keyword) pair does not exists in hashed dictionary
        if keyword_hased==None:
            system_prompt = f"""You will be provided with a keyword. Your task it to find the semantically similar keywords from the below
                                list mentioned within triple backticks:
                                '''{list({row[attribute] for row in self.METADATA if attribute in row})}
                                '''

                                You are expected to return the semantically similar keywords, and if no similar keywords are found in the mentioned list, return 'None'.
                                Ensure to return the response only in python list format, example: ['val1','val2']
                            """
            conversation_history = [SystemMessage(content=system_prompt), HumanMessage(content=keyword)]
            response = self.LLM(conversation_history).content

            try:
                response = ast.literal_eval(response)
            except (ValueError, SyntaxError):
                response = []
            if not isinstance(response, list):
                response = []

            super().store_value(attribute, keyword, response)
            return response

        # If the (Attribute Keyword) pair does exists in hashed dictionary, return it
        else:
            return keyword_hased


    def structure_filter_conditions(self, node):

        if node==None:
            return ""
            
        if ('comparator' in node) and ('attribute' in node) and ('value' in node):
            return str(node)

        output = ""
        if 'operator' in node:
            output += node['operator'].upper() #'&' if node['operator']=='and' else '|' if node['operator']=='or' else '~'
            output += " ("
            for args in node['arguments']:
                output += " ("
                output += self.structure_filter_conditions(args)
                output += ") "
            output += ") "

        return output


    def filter_operations(self, condition):
        comparator, attribute, value = (condition[k] for k in ('comparator', 'attribute', 'value'))
        tokens = self.find_similar_words(attribute, value) if comparator in ('eq', 'ne') and attribute not in ('Project Year', 'idx') else None

        def matches(actual):
            if actual is None or actual == 'None':
                return False
            try:
                if comparator == 'eq': return actual in tokens if tokens is not None else actual == value
                if comparator == 'ne': return actual not in tokens if tokens is not None else actual != value
                if comparator == 'gt': return actual > value
                if comparator == 'gte': return actual >= value
                if comparator == 'lt': return actual < value
                if comparator == 'lte': return actual <= value
                if comparator == 'in': return actual in value
                if comparator == 'nin': return actual not in value
                if comparator == 'contain': return value in actual
                if comparator == 'like': return str(value).casefold() in str(actual).casefold()
            except (TypeError, ValueError):
                return False
            raise ValueError(f'Unsupported comparator: {comparator}')

        return [row['idx'] for row in self.METADATA if 'idx' in row and matches(row.get(attribute))]

    def evaluate_filter(self, node):
        if node is None:
            return set()
        if 'comparator' in node:
            return set(self.filter_operations(node))
        operator = node.get('operator')
        args = node.get('arguments', [])
        if not args:
            raise ValueError('Filter operator requires arguments')
        sets = [self.evaluate_filter(arg) for arg in args]
        if operator == 'and':
            return set.intersection(*sets)
        if operator == 'or':
            return set.union(*sets)
        if operator == 'not' and len(sets) == 1:
            return {row['idx'] for row in self.METADATA if 'idx' in row} - sets[0]
        raise ValueError(f'Invalid filter operator: {operator}')

    def get_conditoned_index(self, conditions):
        temp_idx, curr_idx = 0, 0
        stack = []
        condition_dict = None
        while curr_idx < len(conditions): 
            if conditions[curr_idx] in ['&','|','~', '(',')']:
                stack.append(conditions[curr_idx])
                curr_idx += 1
            elif conditions[curr_idx] == '{':
                temp_idx = curr_idx
                curr_idx += 1
            elif conditions[curr_idx] == '}':
                curr_idx += 1
                condition_dict = ast.literal_eval(conditions[temp_idx:curr_idx])
                indexes = set(self.filter_operations(condition_dict)) # metadatas, attribute, keyword
                stack.append(indexes)
                temp_idx = curr_idx
                #print(type(condition_dict), condition_dict)
            else:
                curr_idx += 1
        return stack


    def evaluate_expression(self, expression):
        if not expression:
            return set()

        stack = []
        current_set = None

        for token in expression:
            if token == '(':
                stack.append(current_set)
                current_set = None
            elif token == ')':
                if stack:
                    prev_set = stack.pop()
                    if current_set is not None:
                        current_set = prev_set & current_set if prev_set is not None else current_set
                else:
                    break
            elif token == '&':
                continue  # Ignore AND operator
            elif token == '|':
                continue  # Ignore OR operator
            elif token == '~':
                continue  # Ignore NOT operator
            elif isinstance(token, set):
                current_set = token

        return current_set if current_set is not None else set()
    

    def main(self, query):

        #print("QUERY: ", query)

        query_constructor = self.define_query_constructor()
        response_query = query_constructor.invoke({"query": query})
        filter_criteria = json.loads(response_query.json())
        #print("FILTER: ", filter_criteria)

        return self.evaluate_filter(filter_criteria['filter'])

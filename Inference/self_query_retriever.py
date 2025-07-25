from langchain.chains.query_constructor.base import AttributeInfo
from langchain.chains.query_constructor.base import StructuredQueryOutputParser, get_query_constructor_prompt
import ast
from langchain.schema import HumanMessage, SystemMessage, AIMessage
import json


class KeywordHashing:
    def __init__(self):
        self.data = {}

    def hash_function(self, key1, key2):
        return hash((key1, key2))

    def store_value(self, key1, key2, value):
        hash_key = self.hash_function(key1, key2)
        if hash_key in self.data:
            self.data[hash_key].append(value)
        else:
            self.data[hash_key] = [value]

    def get_values(self, key1, key2):
        hash_key = self.hash_function(key1, key2)
        return self.data.get(hash_key, None)


class SelfQueryRetriever(KeywordHashing):

    def __init__(self, llm, metadatas) -> None:
        super().__init__()
        self.LLM = llm
        self.METADATA = metadatas


    def define_metadata_attributes(self):
        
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

        keyword_hased = super().get_values(attribute, keyword)
        
        # If the (Attribute Keyword) pair does not exists in hashed dictionary
        if keyword_hased==None:
            system_prompt = f"""You will be provided with a keyword. Your task it to find the semantically similar keywords from the below
                                list mentioned within triple backticks:
                                '''{list({row[attribute] for row in self.METADATA})}
                                '''

                                You are expected to return the semantically similar keywords, and if no similar keywords are found in the mentioned list, return 'None'.
                                Ensure to return the response only in python list format, example: ['val1','val2']
                            """
            conversation_history = [SystemMessage(content=system_prompt), HumanMessage(content=keyword)]
            response = self.LLM(conversation_history).content

            try:
                response = ast.literal_eval(response)
            except:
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

        comparator, attribute, value = condition['comparator'], condition['attribute'], condition['value']

        if comparator == 'eq':
            if attribute != 'Project Year':
                similar_tokens = self.find_similar_words(attribute, value)
                #print(similar_tokens)
                return [row['idx'] for row in self.METADATA if row[attribute] in similar_tokens]
            else:
                return [row['idx'] for row in self.METADATA if value == row[attribute]]
                
        elif comparator == 'ne':
            if attribute != 'Project Year':
                client_names = self.find_similar_words(attribute, value)
                return [row['idx'] for row in self.METADATA if row[attribute] not in client_names]
            else:
                return [row['idx'] for row in self.METADATA if value != row[attribute]]
                
        elif comparator == 'gt':
            return [row['idx'] for row in self.METADATA if (row[attribute]!='None') and (value > row[attribute])]
        elif comparator == 'gte':
            return [row['idx'] for row in self.METADATA if (row[attribute]!='None') and (value >= row[attribute])]
        elif comparator == 'lt':
            return [row['idx'] for row in self.METADATA if (row[attribute]!='None') and (value < row[attribute])]
        elif comparator == 'lte':
            return [row['idx'] for row in self.METADATA if (row[attribute]!='None') and (value <= row[attribute])]
        elif comparator == 'contain':
            return []
        elif comparator == 'like':
            return []
        elif comparator == 'in':
            return [row['idx'] for row in self.METADATA if value in row[attribute]]
        elif comparator == 'nin':
            return [row['idx'] for row in self.METADATA if value not in row[attribute]]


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

        conditions = self.structure_filter_conditions(filter_criteria['filter'])
        conditions = conditions.replace("AND","&").replace("OR","|").replace("NOT","~").strip()
        #print("CONDITIONS: ", conditions)

        stack = self.get_conditoned_index(conditions)
        #print("STACK: ", stack)
        
        filtered_index = self.evaluate_expression(stack)
        #print("INDEX: ", filtered_index)
    
        return filtered_index
import re
import xml.etree.ElementTree as ET

import torch
from torch_geometric.data import Data

def property_to_graph(property: str):
    tokens = tokenize(property)
    ast = parse(tokens)
    return ast_to_graph(ast)


def expression_xml_to_graph(expression: ET.Element):
    ast = expression_xml_to_ast(expression)
    return ast_to_graph(ast)


def property_xml_to_graph(property_node: ET.Element):
    ast = property_xml_to_ast(property_node)
    return ast_to_graph(ast)


def property_xml_to_text(property_node: ET.Element):
    structured_children = [child for child in property_node if child.tag in {"Expression", "Collection", "Value"}]
    if structured_children:
        return ", ".join(_structured_element_to_text(child) for child in structured_children)

    if property_node.text:
        return property_node.text.strip()

    return ""


class ASTNode:
    def __init__(self, op=None, children=None, value=None):
        self.op = op
        self.children = children or []
        self.value = value

    def __repr__(self):
        if self.op:
            return f"{self.op}({', '.join(repr(c) for c in self.children)})"
        else:
            return f"{self.value}"


def expression_xml_to_ast(expression: ET.Element):
    node_type = expression.attrib.get("nodeType", "raw")
    value = expression.attrib.get("value", "")
    children = [expression_xml_to_ast(child) for child in expression.findall("./Expression")]

    if children:
        label = value or node_type.upper()
        return ASTNode(op=label, children=children)

    leaf_value = value or node_type
    return ASTNode(value=leaf_value)


def property_xml_to_ast(property_node: ET.Element):
    property_name = property_node.attrib.get("name", "property")
    children = [
        _structured_element_to_ast(child)
        for child in property_node
        if child.tag in {"Expression", "Collection", "Value"}
    ]

    if not children:
        property_value = property_xml_to_text(property_node)
        if property_value:
            children = [ASTNode(value=property_value)]

    return ASTNode(op=property_name, children=children)


def _structured_element_to_ast(element: ET.Element):
    if element.tag == "Expression":
        return expression_xml_to_ast(element)

    node_type = element.attrib.get("nodeType", element.tag.lower())
    value = element.attrib.get("value", "")
    children = [
        _structured_element_to_ast(child)
        for child in element
        if child.tag in {"Expression", "Collection", "Value"}
    ]

    if children:
        label = value or node_type.upper()
        return ASTNode(op=label, children=children)

    leaf_value = value or (element.text.strip() if element.text else node_type)
    return ASTNode(value=leaf_value)


def _structured_element_to_text(element: ET.Element):
    if element.tag == "Expression":
        return _expression_element_to_text(element)

    if element.tag == "Collection":
        values = [_structured_element_to_text(child) for child in element if child.tag in {"Expression", "Collection", "Value"}]
        return "[" + ", ".join(values) + "]"

    if element.tag == "Value":
        return element.attrib.get("value", element.text.strip() if element.text else "")

    return element.attrib.get("value", element.text.strip() if element.text else "")


def _expression_element_to_text(expression: ET.Element):
    value = expression.attrib.get("value", "")
    children = [
        _structured_element_to_text(child)
        for child in expression
        if child.tag in {"Expression", "Collection", "Value"}
    ]

    if children:
        return f"{value}({', '.join(children)})"

    return value


def tokenize(s):
    # 支持双引号、单引号、反引号、中括号括起字符串为整体，保留其中内容（包括逗号/空格等）
    pattern = r'''("((\\.|[^"\\])*)"|'((\\.|[^'\\])*)'|`((\\.|[^`\\])*)`|\[(\\.|[^\]])*\]|[(),]|[^\s(),'"\[\]`]+)'''
    matches = re.findall(pattern, s)
    tokens = []
    for match in matches:
        token = match[0]
        # 去除两侧包裹符
        if (
            (token.startswith('"') and token.endswith('"')) or
            (token.startswith("'") and token.endswith("'")) or
            (token.startswith("`") and token.endswith("`")) or
            (token.startswith("[") and token.endswith("]"))
        ):
            tokens.append(token[1:-1])
        else:
            tokens.append(token)
    return tokens

def parse(tokens):
    def helper(idx):
        if tokens[idx] == '(':
            idx += 1
            node, idx = helper(idx)
            assert tokens[idx] == ')'
            return node, idx + 1
        elif tokens[idx] not in [',', ')']:
            op = tokens[idx]
            idx += 1
            if idx < len(tokens) and tokens[idx] == '(':
                idx += 1
                children = []
                while True:
                    if tokens[idx] == ')':
                        idx += 1
                        break
                    child, idx = helper(idx)
                    children.append(child)
                    if tokens[idx] == ',':
                        idx += 1
                return ASTNode(op, children), idx
            else:
                return ASTNode(None, value=op), idx
        else:
            raise ValueError(f'Unexpected token: {tokens[idx]}')
    node, _ = helper(0)
    return node

def ast_to_graph(ast):
    node_list = []
    edge_list = []
    def traverse(node, parent_id=None):
        node_id = len(node_list)
        node_list.append(node)
        if parent_id is not None:
            edge_list.append((node_id, parent_id))
        for child in (node.children if node.children else []):
            traverse(child, node_id)
    traverse(ast)
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous() if edge_list else torch.empty((2,0), dtype=torch.long)
    node_types = []
    node_properties = []
    for n in node_list:
        if n.op:
            node_types.append("operator")
            node_properties.append(n.op)
        else:
            node_types.append("variable")
            node_properties.append(str(n.value))
    return Data(
        num_nodes=len(node_list),
        edge_index=edge_index,
        types=node_types,
        properties=node_properties,
    )


if __name__ == '__main__':
    # s = "Amount_Settled"
    # s = "AND(>(AvgScrMath, 560), =(`Charter Funding Type`, 'Directly funded'))"
    s = "AND(=(AdmFName1, ' Dante'), =(AdmLName1, 'Alvarez'))"
    # s = "CAST(REPLACE(user_average_stars, ',', '') AS REAL)"
    tokens = tokenize(s)
    ast = parse(tokens)
    print(ast)

    data = ast_to_graph(ast)
    print(data)
    print(data.properties)

    from src.analyzer.rel_graph_utils import RelGraphUtils
    RelGraphUtils.print_graph(data)

package edu.rihong.sqlplan.service;

import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.AggregateCall;
import org.apache.calcite.rex.RexCall;
import org.apache.calcite.rex.RexDigestIncludeType;
import org.apache.calcite.rex.RexFieldAccess;
import org.apache.calcite.rex.RexInputRef;
import org.apache.calcite.rex.RexLiteral;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.util.ImmutableBitSet;
import org.apache.calcite.util.Pair;
import org.apache.calcite.util.XmlOutput;

import org.checkerframework.checker.nullness.qual.Nullable;

import java.io.PrintWriter;
import java.lang.reflect.Array;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Callback for a relational expression to dump in XML format.
 */
public class RelGraphXmlWriter extends RelGraphWriter {
  //~ Instance fields --------------------------------------------------------

  private final XmlOutput xmlOutput;
  final boolean generic = true;

  //~ Constructors -----------------------------------------------------------

  public RelGraphXmlWriter(PrintWriter pw) {
    super(pw);
    xmlOutput = new XmlOutput(pw);
    xmlOutput.setGlob(true);
    xmlOutput.setCompact(false);
  }

  //~ Methods ----------------------------------------------------------------

  @Override protected void explain_(
      RelNode rel,
      List<Pair<String, @Nullable Object>> values) {
    if (generic) {
      explainGeneric(rel, values);
    } else {
      explainSpecific(rel, values);
    }
  }

  /**
   * Generates generic XML (sometimes called 'element-oriented XML'). Like
   * this:
   *
   * <blockquote>
   * <code>
   * &lt;RelNode id="1" type="Join"&gt;<br>
   * &nbsp;&nbsp;&lt;Property name="condition"&gt;EMP.DEPTNO =
   * DEPT.DEPTNO&lt;/Property&gt;<br>
   * &nbsp;&nbsp;&lt;Inputs&gt;<br>
   * &nbsp;&nbsp;&nbsp;&nbsp;&lt;RelNode id="2" type="Project"&gt;<br>
   * &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&lt;Property name="expr1"&gt;x +
   * y&lt;/Property&gt;<br>
   * &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&lt;Property
   * name="expr2"&gt;45&lt;/Property&gt;<br>
   * &nbsp;&nbsp;&nbsp;&nbsp;&lt;/RelNode&gt;<br>
   * &nbsp;&nbsp;&nbsp;&nbsp;&lt;RelNode id="3" type="TableAccess"&gt;<br>
   * &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&lt;Property
   * name="table"&gt;SALES.EMP&lt;/Property&gt;<br>
   * &nbsp;&nbsp;&nbsp;&nbsp;&lt;/RelNode&gt;<br>
   * &nbsp;&nbsp;&lt;/Inputs&gt;<br>
   * &lt;/RelNode&gt;</code>
   * </blockquote>
   *
   * @param rel    Relational expression
   * @param values List of term-value pairs
   */
  private void explainGeneric(
      RelNode rel,
      List<Pair<String, @Nullable Object>> values) {
    String relType = rel.getRelTypeName();
    final List<String> inputFieldNames = getInputFieldNames(rel);
    xmlOutput.beginBeginTag("RelNode");
    xmlOutput.attribute("type", relType);

    xmlOutput.endBeginTag("RelNode");

    final List<RelNode> inputs = new ArrayList<>();
    for (Pair<String, @Nullable Object> pair : values) {
      if (pair.right instanceof RelNode) {
        inputs.add((RelNode) pair.right);
        continue;
      }
      if (pair.right == null) {
        continue;
      }
      xmlOutput.beginBeginTag("Property");
      xmlOutput.attribute("name", pair.left);
      xmlOutput.endBeginTag("Property");
      writePropertyValue(pair.right, inputFieldNames);
      xmlOutput.endTag("Property");
    }
    xmlOutput.beginTag("Inputs", null);
    spacer.add(2);
    for (RelNode input : inputs) {
      input.explain(this);
    }
    spacer.subtract(2);
    xmlOutput.endTag("Inputs");
    xmlOutput.endTag("RelNode");
  }

  private void writeRexNode(RexNode node, List<String> inputFieldNames) {
    if (node instanceof RexCall call) {
      xmlOutput.beginBeginTag("Expression");
      xmlOutput.attribute("nodeType", "call");
      xmlOutput.attribute("value", call.getOperator().getName());
      xmlOutput.endBeginTag("Expression");
      for (RexNode operand : call.getOperands()) {
        writeRexNode(operand, inputFieldNames);
      }
      xmlOutput.endTag("Expression");
      return;
    }

    if (node instanceof RexInputRef inputRef) {
      xmlOutput.beginBeginTag("Expression");
      xmlOutput.attribute("nodeType", "input_ref");
      xmlOutput.attribute("value", resolveInputFieldName(inputRef, inputFieldNames));
      xmlOutput.endBeginTag("Expression");
      xmlOutput.endTag("Expression");
      return;
    }

    if (node instanceof RexLiteral literal) {
      xmlOutput.beginBeginTag("Expression");
      xmlOutput.attribute("nodeType", "literal");
      // Omit Calcite's type suffix (e.g. 'abc':VARCHAR(65536)) so leaves hold the constant.
      xmlOutput.attribute("value",
          Objects.toString(literal.computeDigest(RexDigestIncludeType.NO_TYPE), "null"));
      xmlOutput.endBeginTag("Expression");
      xmlOutput.endTag("Expression");
      return;
    }

    if (node instanceof RexFieldAccess fieldAccess) {
      xmlOutput.beginBeginTag("Expression");
      xmlOutput.attribute("nodeType", "field_access");
      xmlOutput.attribute("value", fieldAccess.getField().getName());
      xmlOutput.endBeginTag("Expression");
      writeRexNode(fieldAccess.getReferenceExpr(), inputFieldNames);
      xmlOutput.endTag("Expression");
      return;
    }

    xmlOutput.beginBeginTag("Expression");
    xmlOutput.attribute("nodeType", "raw");
    xmlOutput.attribute("value", formatValue(node, inputFieldNames));
    xmlOutput.endBeginTag("Expression");
    xmlOutput.endTag("Expression");
  }

  private void writePropertyValue(@Nullable Object value, List<String> inputFieldNames) {
    if (value == null) {
      return;
    }

    if (value instanceof RexNode rexNode) {
      writeRexNode(rexNode, inputFieldNames);
      return;
    }

    if (value instanceof AggregateCall aggregateCall) {
      writeAggregateCall(aggregateCall, inputFieldNames);
      return;
    }

    if (value instanceof ImmutableBitSet bitSet) {
      // Aggregate group keys: resolve column ordinals to input field names.
      xmlOutput.beginBeginTag("Collection");
      xmlOutput.attribute("nodeType", "list");
      xmlOutput.endBeginTag("Collection");
      for (int index : bitSet) {
        writeFieldRef(index, inputFieldNames);
      }
      xmlOutput.endTag("Collection");
      return;
    }

    if (value instanceof Iterable<?> iterable) {
      writeCollection(iterable, inputFieldNames);
      return;
    }

    if (value.getClass().isArray()) {
      writeArray(value, inputFieldNames);
      return;
    }

    xmlOutput.cdata(formatValue(value, inputFieldNames));
  }

  private void writeCollection(Iterable<?> iterable, List<String> inputFieldNames) {
    xmlOutput.beginBeginTag("Collection");
    xmlOutput.attribute("nodeType", "list");
    xmlOutput.endBeginTag("Collection");
    for (Object item : iterable) {
      writeCollectionItem(item, inputFieldNames);
    }
    xmlOutput.endTag("Collection");
  }

  private void writeArray(Object arrayValue, List<String> inputFieldNames) {
    xmlOutput.beginBeginTag("Collection");
    xmlOutput.attribute("nodeType", "array");
    xmlOutput.endBeginTag("Collection");
    int length = Array.getLength(arrayValue);
    for (int index = 0; index < length; index++) {
      writeCollectionItem(Array.get(arrayValue, index), inputFieldNames);
    }
    xmlOutput.endTag("Collection");
  }

  private void writeCollectionItem(@Nullable Object item, List<String> inputFieldNames) {
    if (item == null) {
      return;
    }

    if (item instanceof RexNode rexNode) {
      writeRexNode(rexNode, inputFieldNames);
      return;
    }

    if (item instanceof Iterable<?> iterable) {
      writeCollection(iterable, inputFieldNames);
      return;
    }

    if (item.getClass().isArray()) {
      writeArray(item, inputFieldNames);
      return;
    }

    xmlOutput.beginBeginTag("Value");
    xmlOutput.attribute("nodeType", "scalar");
    xmlOutput.attribute("value", formatValue(item, inputFieldNames));
    xmlOutput.endBeginTag("Value");
    xmlOutput.endTag("Value");
  }

  /**
   * Writes an aggregate call as an expression tree: the aggregate function is
   * the inner node and its argument columns are the leaves.
   */
  private void writeAggregateCall(AggregateCall call, List<String> inputFieldNames) {
    xmlOutput.beginBeginTag("Expression");
    xmlOutput.attribute("nodeType", "call");
    String name = call.getAggregation().getName();
    xmlOutput.attribute("value", call.isDistinct() ? name + " DISTINCT" : name);
    xmlOutput.endBeginTag("Expression");
    if (call.getArgList().isEmpty()) {
      xmlOutput.beginBeginTag("Expression");
      xmlOutput.attribute("nodeType", "literal");
      xmlOutput.attribute("value", "*");
      xmlOutput.endBeginTag("Expression");
      xmlOutput.endTag("Expression");
    }
    for (int index : call.getArgList()) {
      writeFieldRef(index, inputFieldNames);
    }
    if (call.filterArg >= 0) {
      xmlOutput.beginBeginTag("Expression");
      xmlOutput.attribute("nodeType", "call");
      xmlOutput.attribute("value", "FILTER");
      xmlOutput.endBeginTag("Expression");
      writeFieldRef(call.filterArg, inputFieldNames);
      xmlOutput.endTag("Expression");
    }
    xmlOutput.endTag("Expression");
  }

  private void writeFieldRef(int index, List<String> inputFieldNames) {
    xmlOutput.beginBeginTag("Expression");
    xmlOutput.attribute("nodeType", "input_ref");
    xmlOutput.attribute("value", resolveInputFieldName(index, inputFieldNames));
    xmlOutput.endBeginTag("Expression");
    xmlOutput.endTag("Expression");
  }

  private String resolveInputFieldName(RexInputRef inputRef, List<String> inputFieldNames) {
    return resolveInputFieldName(inputRef.getIndex(), inputFieldNames);
  }

  private String resolveInputFieldName(int index, List<String> inputFieldNames) {
    if (index >= 0 && index < inputFieldNames.size()) {
      String inputFieldName = inputFieldNames.get(index);
      return inputFieldName.contains(" ") ? "`" + inputFieldName + "`" : inputFieldName;
    }
    return "$" + index;
  }

  /**
   * Generates specific XML (sometimes called 'attribute-oriented XML'). Like
   * this:
   *
   * <blockquote><pre>
   * &lt;Join condition="EMP.DEPTNO = DEPT.DEPTNO"&gt;
   *   &lt;Project expr1="x + y" expr2="42"&gt;
   *   &lt;TableAccess table="SALES.EMPS"&gt;
   * &lt;/Join&gt;
   * </pre></blockquote>
   *
   * @param rel    Relational expression
   * @param values List of term-value pairs
   */
  private void explainSpecific(
      RelNode rel,
      List<Pair<String, @Nullable Object>> values) {
    String tagName = rel.getRelTypeName();
    xmlOutput.beginBeginTag(tagName);
    xmlOutput.attribute("id", rel.getId() + "");

    for (Pair<String, @Nullable Object> value : values) {
      if (value.right instanceof RelNode) {
        continue;
      }
      xmlOutput.attribute(
          value.left,
          Objects.toString(value.right));
    }
    xmlOutput.endBeginTag(tagName);
    spacer.add(2);
    for (RelNode input : rel.getInputs()) {
      input.explain(this);
    }
    spacer.subtract(2);
  }
}

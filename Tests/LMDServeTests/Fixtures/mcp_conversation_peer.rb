#!/usr/bin/env ruby

require 'json'

class ConversationPeer
  def initialize
    @issued_record = false
  end

  def call(method, parameters)
    case method
    when 'initialize'
      {
        protocolVersion: parameters.fetch('protocolVersion'),
        capabilities: { tools: {} },
        serverInfo: { name: 'conversation-fixture', version: '1' }
      }
    when 'tools/list'
      return { tools: [tool('detail', 'record', 'string')] } if parameters['cursor'] == 'detail'

      { tools: [tool('lookup', 'number', 'integer')], nextCursor: 'detail' }
    when 'tools/call'
      execute(parameters)
    else
      raise ArgumentError, "Unsupported fixture method #{method}."
    end
  end

  private

  def tool(name, argument, type)
    {
      name: name,
      inputSchema: { type: 'object', properties: { argument => { type: type } }, required: [argument] }
    }
  end

  def execute(parameters)
    arguments = parameters.fetch('arguments')
    case parameters.fetch('name')
    when 'lookup'
      raise ArgumentError, 'Expected record number 42.' unless arguments == { 'number' => 42 }
      @issued_record = true
      text = 'record-42'
    when 'detail'
      raise ArgumentError, 'Request a record before looking up its details.' unless @issued_record
      raise ArgumentError, 'Use the record returned by lookup.' unless arguments == { 'record' => 'record-42' }
      text = 'detail for record-42'
    else
      raise ArgumentError, 'Unknown fixture tool.'
    end
    { content: [{ type: 'text', text: text }], structuredContent: { value: text }, isError: false }
  end
end

peer = ConversationPeer.new
$stdin.each_line do |line|
  request = JSON.parse(line)
  next unless request.key?('id')

  response = { jsonrpc: '2.0', id: request.fetch('id') }
  begin
    response[:result] = peer.call(request.fetch('method'), request.fetch('params', {}))
  rescue ArgumentError, KeyError => error
    response[:error] = { code: -32_602, message: error.message }
  end
  $stdout.puts(JSON.generate(response))
  $stdout.flush
end
